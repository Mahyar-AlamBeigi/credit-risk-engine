"""Zero-Leakage Point-in-Time (ASOF) Cashflow Feature Store using DuckDB & Polars.

Guarantees:
1. Strict temporal boundary: only transactions with `tx.timestamp <= app.application_ts`
   are ever visible to feature computation, eliminating all lookahead leakage.
2. Exact offline/online parity: both batch DataFrame extraction and single-application
   real-time scoring execute the exact same DuckDB ASOF + Polars pipeline.
"""

from __future__ import annotations

from datetime import timedelta
import math
from typing import Iterable

import duckdb
import polars as pl

from src.config import DEFAULT_CONFIG, EngineConfig
from src.schemas import LedgerTransaction, LoanApplication, TxCategory, TxDirection


# Features excluding `period_t` (which is expanded per survival period during modeling)
STATIC_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    col for col in DEFAULT_CONFIG.model.feature_columns if col != "period_t"
)


class PITFeatureStore:
    """Point-in-Time cashflow & behavioral feature store backed by DuckDB and Polars."""

    def __init__(self, config: EngineConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.feat_cfg = config.features
        self.econ_cfg = config.economics

    def compute_batch(
        self,
        applications_df: pl.DataFrame,
        transactions_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """Compute strictly Point-in-Time features for a batch of loan applications."""
        if applications_df.height == 0:
            schema: dict[str, pl.DataType] = {"application_id": pl.Utf8, "applicant_id": pl.Utf8}
            for col in STATIC_FEATURE_COLUMNS:
                schema[col] = pl.Float64
            return pl.DataFrame(schema=schema)

        apps_norm = applications_df.select([
            pl.col("application_id").cast(pl.Utf8),
            pl.col("applicant_id").cast(pl.Utf8),
            pl.col("application_ts").cast(pl.Datetime("us", "UTC")),
            pl.col("requested_amount_irr").cast(pl.Float64),
            pl.col("requested_tenor_months").cast(pl.Float64),
            pl.col("declared_monthly_income_irr").cast(pl.Float64),
        ]).sort(["application_ts", "application_id"])

        if transactions_df.height == 0:
            txs_norm = pl.DataFrame(
                schema={
                    "tx_id": pl.Utf8,
                    "applicant_id": pl.Utf8,
                    "timestamp": pl.Datetime("us", "UTC"),
                    "direction": pl.Utf8,
                    "amount_irr": pl.Float64,
                    "balance_after_irr": pl.Float64,
                    "category": pl.Utf8,
                    "channel": pl.Utf8,
                    "counterparty_id": pl.Utf8,
                }
            )
        else:
            txs_norm = transactions_df.select([
                pl.col("tx_id").cast(pl.Utf8),
                pl.col("applicant_id").cast(pl.Utf8),
                pl.col("timestamp").cast(pl.Datetime("us", "UTC")),
                pl.col("direction").cast(pl.Utf8),
                pl.col("amount_irr").cast(pl.Float64),
                pl.col("balance_after_irr").cast(pl.Float64),
                pl.col("category").cast(pl.Utf8),
                pl.col("channel").cast(pl.Utf8),
                pl.col("counterparty_id").cast(pl.Utf8),
            ]).sort(["timestamp", "tx_id"])

        # Step 1: Polars join_asof for exact ASOF closing balance immediately <= application_ts
        asof_bal = (
            apps_norm.sort("application_ts")
            .join_asof(
                txs_norm.select([
                    pl.col("applicant_id"),
                    pl.col("timestamp"),
                    pl.col("balance_after_irr").alias("balance_asof_irr"),
                ]).sort("timestamp"),
                left_on="application_ts",
                right_on="timestamp",
                by="applicant_id",
                strategy="backward",
                check_sortedness=False,
            )
            .select([
                "application_id",
                pl.col("balance_asof_irr").fill_null(0.0),
            ])
        )

        # Step 2: DuckDB strictly Point-in-Time window, volatility, drain, and circular-flow SQL
        con = duckdb.connect(":memory:")
        try:
            con.register("apps_tbl", apps_norm.to_arrow())
            con.register("txs_tbl", txs_norm.to_arrow())

            low_bal_thr = float(self.feat_cfg.low_balance_threshold_irr)
            payday_hrs = int(self.feat_cfg.payday_drain_hours)
            circ_hrs = int(self.feat_cfg.circular_match_window_hours)
            circ_tol = float(self.feat_cfg.circular_amount_tolerance)

            sql = f"""
            WITH pit_tx AS (
                SELECT
                    a.application_id,
                    a.applicant_id,
                    a.application_ts,
                    t.tx_id,
                    t.timestamp AS tx_ts,
                    t.direction,
                    t.amount_irr,
                    t.balance_after_irr,
                    t.category,
                    t.channel,
                    t.counterparty_id,
                    EPOCH(a.application_ts - t.timestamp) / 86400.0 AS days_before_app
                FROM apps_tbl a
                LEFT JOIN txs_tbl t
                    ON a.applicant_id = t.applicant_id
                   AND t.timestamp <= a.application_ts
            ),
            base_agg AS (
                SELECT
                    application_id,
                    COALESCE(MAX(days_before_app), 0.0) AS observed_history_days,

                    -- Balance stats
                    AVG(CASE WHEN tx_id IS NOT NULL AND days_before_app <= 30.0 THEN balance_after_irr END) AS avg_balance_30d_irr,
                    MIN(CASE WHEN tx_id IS NOT NULL AND days_before_app <= 30.0 THEN balance_after_irr END) AS min_balance_30d_irr,
                    AVG(CASE WHEN tx_id IS NOT NULL AND days_before_app <= 90.0 THEN balance_after_irr END) AS avg_balance_90d_irr,
                    AVG(CASE WHEN tx_id IS NOT NULL AND days_before_app <= 30.0 THEN CASE WHEN balance_after_irr <= {low_bal_thr} THEN 1.0 ELSE 0.0 END END) AS zero_balance_tx_share_30d,

                    -- Inflows & Outflows
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app <= 7.0 THEN amount_irr ELSE 0.0 END), 0.0) AS inflow_7d_irr,
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app <= 30.0 THEN amount_irr ELSE 0.0 END), 0.0) AS inflow_30d_irr,
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS inflow_90d_irr,
                    COALESCE(SUM(CASE WHEN direction = 'DEBIT' AND days_before_app <= 30.0 THEN amount_irr ELSE 0.0 END), 0.0) AS outflow_30d_irr,
                    COALESCE(SUM(CASE WHEN direction = 'DEBIT' AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS outflow_90d_irr,

                    -- Monthly buckets (m1: 0-30d, m2: 30-60d, m3: 60-90d) for income CV & salary regularity
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app <= 30.0 THEN amount_irr ELSE 0.0 END), 0.0) AS m1_inflow,
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app > 30.0 AND days_before_app <= 60.0 THEN amount_irr ELSE 0.0 END), 0.0) AS m2_inflow,
                    COALESCE(SUM(CASE WHEN direction = 'CREDIT' AND days_before_app > 60.0 AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS m3_inflow,

                    COALESCE(MAX(CASE WHEN category = 'SALARY' AND days_before_app <= 30.0 THEN 1 ELSE 0 END), 0) AS sal_b1,
                    COALESCE(MAX(CASE WHEN category = 'SALARY' AND days_before_app > 30.0 AND days_before_app <= 60.0 THEN 1 ELSE 0 END), 0) AS sal_b2,
                    COALESCE(MAX(CASE WHEN category = 'SALARY' AND days_before_app > 60.0 AND days_before_app <= 90.0 THEN 1 ELSE 0 END), 0) AS sal_b3,
                    COALESCE(SUM(CASE WHEN category = 'SALARY' AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS salary_inflow_90d_irr,
                    COALESCE(AVG(CASE WHEN category = 'SALARY' AND days_before_app <= 90.0 THEN amount_irr END), 0.0) AS salary_mean_90d,
                    COALESCE(STDDEV_POP(CASE WHEN category = 'SALARY' AND days_before_app <= 90.0 THEN amount_irr END), 0.0) AS salary_std_90d,
                    COUNT(CASE WHEN category = 'SALARY' AND days_before_app <= 90.0 THEN 1 END) AS salary_count_90d,

                    -- Spending composition
                    COALESCE(SUM(CASE WHEN category IN ('POS_ESSENTIAL', 'RENT_UTILITY') AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS essential_spend_90d_irr,
                    COALESCE(SUM(CASE WHEN category = 'ATM_CASH' AND days_before_app <= 90.0 THEN amount_irr ELSE 0.0 END), 0.0) AS atm_cash_90d_irr,

                    -- Existing debt obligations & BNPL loan stacking
                    COALESCE(SUM(CASE WHEN category IN ('BNPL_REPAY', 'LOAN_INSTALLMENT') AND days_before_app <= 30.0 THEN amount_irr ELSE 0.0 END), 0.0) AS existing_debt_service_30d_irr,
                    COUNT(DISTINCT CASE WHEN (
                        category IN ('BNPL_REPAY', 'LOAN_INSTALLMENT', 'BNPL_DISBURSEMENT')
                        OR counterparty_id LIKE 'BNPL_%'
                        OR counterparty_id LIKE 'LOAN_%'
                    ) AND days_before_app <= 30.0 THEN counterparty_id END) AS bnpl_counterparty_count_30d,
                    COUNT(CASE WHEN category = 'BNPL_DISBURSEMENT' AND days_before_app <= 14.0 THEN 1 END) AS bnpl_recent_disbursements_14d,

                    -- Distress / NSF & P2P volume
                    COUNT(CASE WHEN category = 'NSF_OR_BOUNCE' AND days_before_app <= 30.0 THEN 1 END) AS nsf_bounce_count_30d,
                    COUNT(CASE WHEN category = 'NSF_OR_BOUNCE' AND days_before_app <= 90.0 THEN 1 END) AS nsf_bounce_count_90d,
                    COALESCE(SUM(CASE WHEN category = 'P2P_IN' AND days_before_app <= 30.0 THEN amount_irr ELSE 0.0 END), 0.0) AS p2p_in_30d_irr,
                    COUNT(CASE WHEN tx_id IS NOT NULL AND days_before_app <= 90.0 THEN 1 END) AS tx_count_90d
                FROM pit_tx
                GROUP BY application_id
            ),
            -- Payday 48h post-salary drain strictly capped at application_ts
            salary_credits AS (
                SELECT
                    application_id,
                    tx_id AS sal_tx_id,
                    tx_ts AS sal_ts,
                    amount_irr AS sal_amt,
                    application_ts
                FROM pit_tx
                WHERE category = 'SALARY' AND days_before_app <= 90.0
            ),
            salary_drains AS (
                SELECT
                    s.application_id,
                    p.tx_id AS debit_tx_id,
                    p.amount_irr AS debit_amt
                FROM salary_credits s
                JOIN pit_tx p
                    ON s.application_id = p.application_id
                   AND p.direction = 'DEBIT'
                   AND p.tx_ts > s.sal_ts
                   AND p.tx_ts <= LEAST(s.sal_ts + INTERVAL '{payday_hrs} hours', s.application_ts)
                GROUP BY s.application_id, p.tx_id, p.amount_irr
            ),
            payday_agg AS (
                SELECT
                    s.application_id,
                    SUM(s.sal_amt) AS total_sal_90d,
                    COALESCE((SELECT SUM(d.debit_amt) FROM salary_drains d WHERE d.application_id = s.application_id), 0.0) AS total_drain_48h
                FROM salary_credits s
                GROUP BY s.application_id
            ),
            -- 1-to-1 Circular P2P roundtrip detector within 24h & tolerance +/- 2.5%
            p2p_in_30 AS (
                SELECT application_id, tx_id AS in_id, tx_ts AS in_ts, amount_irr AS in_amt
                FROM pit_tx
                WHERE category = 'P2P_IN' AND days_before_app <= 30.0
            ),
            p2p_out_30 AS (
                SELECT application_id, tx_id AS out_id, tx_ts AS out_ts, amount_irr AS out_amt
                FROM pit_tx
                WHERE category = 'P2P_OUT' AND days_before_app <= 30.0
            ),
            p2p_candidates AS (
                SELECT
                    i.application_id,
                    i.in_id,
                    i.in_amt,
                    o.out_id,
                    ABS(o.out_amt - i.in_amt) / NULLIF(i.in_amt, 0.0) AS rel_diff,
                    EPOCH(o.out_ts - i.in_ts) AS dt_sec
                FROM p2p_in_30 i
                JOIN p2p_out_30 o
                    ON i.application_id = o.application_id
                   AND o.out_ts > i.in_ts
                   AND o.out_ts <= i.in_ts + INTERVAL '{circ_hrs} hours'
                   AND ABS(o.out_amt - i.in_amt) / NULLIF(i.in_amt, 0.0) <= {circ_tol}
            ),
            p2p_dedup_in AS (
                SELECT *
                FROM (
                    SELECT *,
                        ROW_NUMBER() OVER (PARTITION BY application_id, in_id ORDER BY rel_diff ASC, dt_sec ASC) AS rn_in
                    FROM p2p_candidates
                )
                WHERE rn_in = 1
            ),
            p2p_dedup_both AS (
                SELECT *
                FROM (
                    SELECT *,
                        ROW_NUMBER() OVER (PARTITION BY application_id, out_id ORDER BY rel_diff ASC, dt_sec ASC) AS rn_out
                    FROM p2p_dedup_in
                )
                WHERE rn_out = 1
            ),
            circular_agg AS (
                SELECT
                    application_id,
                    COUNT(*) AS rapid_p2p_roundtrip_count_30d,
                    COALESCE(SUM(in_amt), 0.0) AS circular_matched_in_30d_irr
                FROM p2p_dedup_both
                GROUP BY application_id
            )
            SELECT
                a.application_id,
                a.applicant_id,
                a.requested_amount_irr,
                a.requested_tenor_months,
                a.declared_monthly_income_irr,
                b.observed_history_days,
                COALESCE(b.avg_balance_30d_irr, 0.0) AS avg_balance_30d_irr,
                COALESCE(b.min_balance_30d_irr, 0.0) AS min_balance_30d_irr,
                COALESCE(b.avg_balance_90d_irr, 0.0) AS avg_balance_90d_irr,
                COALESCE(b.zero_balance_tx_share_30d, 0.0) AS zero_balance_tx_share_30d,
                b.inflow_7d_irr,
                b.inflow_30d_irr,
                b.inflow_90d_irr,
                b.outflow_30d_irr,
                b.outflow_90d_irr,
                b.m1_inflow,
                b.m2_inflow,
                b.m3_inflow,
                b.sal_b1,
                b.sal_b2,
                b.sal_b3,
                b.salary_count_90d,
                b.salary_mean_90d,
                b.salary_std_90d,
                b.essential_spend_90d_irr,
                b.atm_cash_90d_irr,
                b.existing_debt_service_30d_irr,
                b.bnpl_counterparty_count_30d,
                b.bnpl_recent_disbursements_14d,
                b.nsf_bounce_count_30d,
                b.nsf_bounce_count_90d,
                b.p2p_in_30d_irr,
                b.tx_count_90d,
                COALESCE(p.total_sal_90d, 0.0) AS total_sal_90d,
                COALESCE(p.total_drain_48h, 0.0) AS total_drain_48h,
                COALESCE(c.rapid_p2p_roundtrip_count_30d, 0) AS rapid_p2p_roundtrip_count_30d,
                COALESCE(c.circular_matched_in_30d_irr, 0.0) AS circular_matched_in_30d_irr
            FROM apps_tbl a
            LEFT JOIN base_agg b ON a.application_id = b.application_id
            LEFT JOIN payday_agg p ON a.application_id = p.application_id
            LEFT JOIN circular_agg c ON a.application_id = c.application_id
            """
            raw_agg = pl.from_arrow(con.sql(sql).to_arrow_table())
        finally:
            con.close()

        # Step 3: Join exact ASOF balance and derive final Polars vectorized features
        joined = raw_agg.join(asof_bal, on="application_id", how="left").with_columns(
            pl.col("balance_asof_irr").fill_null(0.0)
        )

        income_floor = float(self.feat_cfg.income_floor_irr)
        daily_floor = float(self.feat_cfg.daily_spend_floor_irr)
        markup_rate = float(self.econ_cfg.monthly_financing_markup_rate)

        # Monthly income CV across 3 prior 30-day buckets
        mean_m = (pl.col("m1_inflow") + pl.col("m2_inflow") + pl.col("m3_inflow")) / 3.0
        var_m = (
            (pl.col("m1_inflow") - mean_m).pow(2)
            + (pl.col("m2_inflow") - mean_m).pow(2)
            + (pl.col("m3_inflow") - mean_m).pow(2)
        ) / 3.0
        std_m = var_m.sqrt()

        # Effective monthly inflow (excl. detected circular wash inflows) for DSTIR denominator
        observed_monthly_inflow = (
            (pl.col("inflow_90d_irr") - pl.col("circular_matched_in_30d_irr")).clip(lower_bound=0.0) / 3.0
        ).clip(lower_bound=income_floor)

        proposed_installment = (
            pl.col("requested_amount_irr")
            * (1.0 + markup_rate * pl.col("requested_tenor_months"))
            / pl.col("requested_tenor_months").clip(lower_bound=1.0)
        )

        daily_outflow = (pl.col("outflow_90d_irr") / 90.0).clip(lower_bound=daily_floor)

        sal_bucket_frac = (pl.col("sal_b1") + pl.col("sal_b2") + pl.col("sal_b3")) / 3.0
        sal_amt_stab = (
            pl.when(pl.col("salary_count_90d") >= 2)
            .then((1.0 - (pl.col("salary_std_90d") / pl.col("salary_mean_90d").clip(lower_bound=1.0))).clip(0.0, 1.0))
            .otherwise(pl.when(pl.col("salary_count_90d") == 1).then(0.5).otherwise(0.0))
        )

        features_df = joined.with_columns([
            (pl.col("requested_amount_irr") / 1_000_000.0).alias("requested_amount_m_irr"),
            pl.col("requested_tenor_months").cast(pl.Float64).alias("requested_tenor_months"),
            (pl.col("balance_asof_irr") / 1_000_000.0).alias("balance_asof_m_irr"),
            (
                pl.when(pl.col("tx_count_90d") > 0)
                .then(pl.col("avg_balance_30d_irr"))
                .otherwise(pl.col("balance_asof_irr"))
                / 1_000_000.0
            ).alias("avg_balance_30d_m_irr"),
            (
                pl.when(pl.col("tx_count_90d") > 0)
                .then(pl.col("min_balance_30d_irr"))
                .otherwise(pl.col("balance_asof_irr"))
                / 1_000_000.0
            ).alias("min_balance_30d_m_irr"),
            (pl.col("avg_balance_30d_irr") / daily_outflow).clip(0.0, 365.0).alias("liquidity_buffer_days"),
            (
                pl.col("avg_balance_30d_irr")
                / pl.col("avg_balance_90d_irr").clip(lower_bound=income_floor)
            )
            .clip(0.0, 5.0)
            .alias("balance_trend_ratio"),
            pl.col("zero_balance_tx_share_30d").cast(pl.Float64),
            (pl.col("inflow_30d_irr") / 1_000_000.0).alias("inflow_30d_m_irr"),
            (pl.col("inflow_90d_irr") / 1_000_000.0).alias("inflow_90d_m_irr"),
            (pl.col("outflow_30d_irr") / 1_000_000.0).alias("outflow_30d_m_irr"),
            (
                (pl.col("inflow_90d_irr") - pl.col("outflow_90d_irr"))
                / pl.col("inflow_90d_irr").clip(lower_bound=income_floor)
            )
            .clip(-2.0, 1.0)
            .alias("net_cashflow_margin_90d"),
            (0.70 * sal_bucket_frac + 0.30 * sal_amt_stab).clip(0.0, 1.0).alias("salary_regularity_score"),
            (
                pl.when(mean_m > income_floor)
                .then(std_m / mean_m)
                .otherwise(1.0)
            )
            .clip(0.0, 3.0)
            .alias("income_volatility_cv"),
            (pl.col("declared_monthly_income_irr") / observed_monthly_inflow)
            .clip(0.0, 10.0)
            .alias("declared_vs_observed_income_ratio"),
            (
                pl.when(pl.col("total_sal_90d") > 0.0)
                .then(pl.col("total_drain_48h") / pl.col("total_sal_90d"))
                .otherwise(0.0)
            )
            .clip(0.0, 1.0)
            .alias("payday_48h_drain_ratio"),
            (
                pl.col("essential_spend_90d_irr")
                / pl.col("outflow_90d_irr").clip(lower_bound=income_floor)
            )
            .clip(0.0, 1.0)
            .alias("essential_spend_share_90d"),
            (
                pl.col("atm_cash_90d_irr")
                / pl.col("outflow_90d_irr").clip(lower_bound=income_floor)
            )
            .clip(0.0, 1.0)
            .alias("atm_cash_ratio_90d"),
            (pl.col("existing_debt_service_30d_irr") / 1_000_000.0).alias("existing_debt_service_30d_m_irr"),
            (proposed_installment / 1_000_000.0).alias("proposed_monthly_installment_m_irr"),
            ((pl.col("existing_debt_service_30d_irr") + proposed_installment) / observed_monthly_inflow)
            .clip(0.0, 5.0)
            .alias("pro_forma_dstir"),
            pl.col("bnpl_counterparty_count_30d").cast(pl.Float64),
            pl.col("bnpl_recent_disbursements_14d").cast(pl.Float64),
            pl.col("nsf_bounce_count_30d").cast(pl.Float64),
            pl.col("nsf_bounce_count_90d").cast(pl.Float64),
            (
                pl.when(pl.col("p2p_in_30d_irr") > 0.0)
                .then(pl.col("circular_matched_in_30d_irr") / pl.col("p2p_in_30d_irr"))
                .otherwise(0.0)
            )
            .clip(0.0, 1.0)
            .alias("circular_flow_ratio_30d"),
            pl.col("rapid_p2p_roundtrip_count_30d").cast(pl.Float64),
            (
                (pl.col("inflow_7d_irr") / 7.0)
                / (pl.col("inflow_90d_irr") / 90.0).clip(lower_bound=daily_floor)
            )
            .clip(0.0, 15.0)
            .alias("inflow_spike_ratio_7d_vs_90d"),
            pl.col("observed_history_days").cast(pl.Float64),
            pl.col("tx_count_90d").cast(pl.Float64),
        ])

        ordered_cols = ["application_id", "applicant_id", *STATIC_FEATURE_COLUMNS]
        return features_df.select(ordered_cols)

    def compute_single(
        self,
        application: LoanApplication,
        transactions: Iterable[LedgerTransaction],
    ) -> tuple[dict[str, float], int]:
        """Fast low-latency (<1ms) single-applicant PIT kernel matching compute_batch exactly.

        Returns:
            Tuple of (feature_dict, pit_tx_count_used)
        """
        app_ts = application.application_ts
        pit_txs = [
            tx
            for tx in transactions
            if tx.applicant_id == application.applicant_id and tx.timestamp <= app_ts
        ]
        pit_txs.sort(key=lambda t: (t.timestamp, t.tx_id))
        pit_count = len(pit_txs)

        low_bal_thr = float(self.feat_cfg.low_balance_threshold_irr)
        payday_hrs = int(self.feat_cfg.payday_drain_hours)
        circ_hrs = int(self.feat_cfg.circular_match_window_hours)
        circ_tol = float(self.feat_cfg.circular_amount_tolerance)
        income_floor = float(self.feat_cfg.income_floor_irr)
        daily_floor = float(self.feat_cfg.daily_spend_floor_irr)
        markup_rate = float(self.econ_cfg.monthly_financing_markup_rate)

        balance_asof_irr = float(pit_txs[-1].balance_after_irr) if pit_txs else 0.0
        observed_history_days = 0.0

        bal_30_sum = 0.0
        bal_30_cnt = 0
        min_bal_30: float | None = None
        zero_bal_30_cnt = 0
        bal_90_sum = 0.0
        bal_90_cnt = 0

        inflow_7d = 0.0
        inflow_30d = 0.0
        inflow_90d = 0.0
        outflow_30d = 0.0
        outflow_90d = 0.0

        m1_inflow = 0.0
        m2_inflow = 0.0
        m3_inflow = 0.0

        sal_b1 = 0
        sal_b2 = 0
        sal_b3 = 0
        salary_90d_amts: list[float] = []
        salary_credits: list[tuple[object, float]] = []

        essential_90d = 0.0
        atm_90d = 0.0
        existing_debt_30d = 0.0
        bnpl_cps: set[str] = set()
        bnpl_disb_14d = 0
        nsf_30d = 0
        nsf_90d = 0
        p2p_in_30d_irr = 0.0
        tx_count_90d = 0

        p2p_in_30: list[tuple[str, object, float]] = []
        p2p_out_30: list[tuple[str, object, float]] = []
        debits_90d: list[tuple[str, object, float]] = []

        for tx in pit_txs:
            days_before = (app_ts - tx.timestamp).total_seconds() / 86400.0
            if days_before > observed_history_days:
                observed_history_days = days_before

            amt = float(tx.amount_irr)
            bal = float(tx.balance_after_irr)
            is_credit = tx.direction == TxDirection.CREDIT
            cat = tx.category
            cp = tx.counterparty_id

            if days_before <= 30.0:
                bal_30_sum += bal
                bal_30_cnt += 1
                if min_bal_30 is None or bal < min_bal_30:
                    min_bal_30 = bal
                if bal <= low_bal_thr:
                    zero_bal_30_cnt += 1

            if days_before <= 90.0:
                tx_count_90d += 1
                bal_90_sum += bal
                bal_90_cnt += 1

                if is_credit:
                    inflow_90d += amt
                    if days_before <= 7.0:
                        inflow_7d += amt
                    if days_before <= 30.0:
                        inflow_30d += amt
                        m1_inflow += amt
                    elif days_before <= 60.0:
                        m2_inflow += amt
                    else:
                        m3_inflow += amt
                else:
                    outflow_90d += amt
                    debits_90d.append((tx.tx_id, tx.timestamp, amt))
                    if days_before <= 30.0:
                        outflow_30d += amt

                if cat == TxCategory.SALARY:
                    salary_90d_amts.append(amt)
                    salary_credits.append((tx.timestamp, amt))
                    if days_before <= 30.0:
                        sal_b1 = 1
                    elif days_before <= 60.0:
                        sal_b2 = 1
                    else:
                        sal_b3 = 1

                if cat in (TxCategory.POS_ESSENTIAL, TxCategory.RENT_UTILITY):
                    essential_90d += amt
                if cat == TxCategory.ATM_CASH:
                    atm_90d += amt

                if cat == TxCategory.NSF_OR_BOUNCE:
                    nsf_90d += 1
                    if days_before <= 30.0:
                        nsf_30d += 1

                if days_before <= 30.0:
                    if cat in (TxCategory.BNPL_REPAY, TxCategory.LOAN_INSTALLMENT):
                        existing_debt_30d += amt
                    if (
                        cat in (TxCategory.BNPL_REPAY, TxCategory.LOAN_INSTALLMENT, TxCategory.BNPL_DISBURSEMENT)
                        or cp.startswith("BNPL_")
                        or cp.startswith("LOAN_")
                    ):
                        bnpl_cps.add(cp)
                    if cat == TxCategory.P2P_IN:
                        p2p_in_30d_irr += amt
                        p2p_in_30.append((tx.tx_id, tx.timestamp, amt))
                    elif cat == TxCategory.P2P_OUT:
                        p2p_out_30.append((tx.tx_id, tx.timestamp, amt))

                if days_before <= 14.0 and cat == TxCategory.BNPL_DISBURSEMENT:
                    bnpl_disb_14d += 1

        avg_bal_30 = (bal_30_sum / bal_30_cnt) if bal_30_cnt > 0 else 0.0
        min_bal_30_val = min_bal_30 if min_bal_30 is not None else 0.0
        avg_bal_90 = (bal_90_sum / bal_90_cnt) if bal_90_cnt > 0 else 0.0
        zero_bal_share_30 = (zero_bal_30_cnt / bal_30_cnt) if bal_30_cnt > 0 else 0.0

        # Payday 48h drain capped at app_ts (deduplicated per debit tx_id)
        total_sal_90d = sum(amt for _, amt in salary_credits)
        drained_ids: set[str] = set()
        total_drain_48h = 0.0
        if salary_credits and debits_90d:
            window_td = timedelta(hours=payday_hrs)
            for sal_ts, _ in salary_credits:
                end_ts = min(sal_ts + window_td, app_ts)  # type: ignore[operator]
                for d_id, d_ts, d_amt in debits_90d:
                    if d_id not in drained_ids and sal_ts < d_ts <= end_ts:  # type: ignore[operator]
                        drained_ids.add(d_id)
                        total_drain_48h += d_amt

        # Exact 2-step 1-to-1 circular P2P matching identical to DuckDB CTEs
        rapid_roundtrip_count = 0
        circular_matched_in = 0.0
        if p2p_in_30 and p2p_out_30:
            circ_sec = float(circ_hrs * 3600)
            best_for_in: dict[str, tuple[float, float, str, float]] = {}
            for in_id, in_ts, in_amt in p2p_in_30:
                if in_amt <= 0.0:
                    continue
                for out_id, out_ts, out_amt in p2p_out_30:
                    dt_sec = (out_ts - in_ts).total_seconds()  # type: ignore[operator]
                    if 0.0 < dt_sec <= circ_sec:
                        rel_diff = abs(out_amt - in_amt) / in_amt
                        if rel_diff <= circ_tol:
                            cand = (rel_diff, dt_sec, out_id, in_amt)
                            prev = best_for_in.get(in_id)
                            if prev is None or (cand[0], cand[1]) < (prev[0], prev[1]):
                                best_for_in[in_id] = cand
            best_for_out: dict[str, tuple[float, float, float]] = {}
            for rel_diff, dt_sec, out_id, in_amt in best_for_in.values():
                prev_out = best_for_out.get(out_id)
                if prev_out is None or (rel_diff, dt_sec) < (prev_out[0], prev_out[1]):
                    best_for_out[out_id] = (rel_diff, dt_sec, in_amt)
            rapid_roundtrip_count = len(best_for_out)
            circular_matched_in = sum(item[2] for item in best_for_out.values())

        mean_m = (m1_inflow + m2_inflow + m3_inflow) / 3.0
        var_m = ((m1_inflow - mean_m) ** 2 + (m2_inflow - mean_m) ** 2 + (m3_inflow - mean_m) ** 2) / 3.0
        std_m = math.sqrt(var_m)

        observed_monthly_inflow = max(max(inflow_90d - circular_matched_in, 0.0) / 3.0, income_floor)
        req_amt = float(application.requested_amount_irr)
        req_tenor = float(application.requested_tenor_months)
        proposed_installment = req_amt * (1.0 + markup_rate * req_tenor) / max(req_tenor, 1.0)
        daily_outflow = max(outflow_90d / 90.0, daily_floor)

        sal_bucket_frac = (sal_b1 + sal_b2 + sal_b3) / 3.0
        sal_cnt = len(salary_90d_amts)
        if sal_cnt >= 2:
            sal_mean = sum(salary_90d_amts) / sal_cnt
            sal_var = sum((x - sal_mean) ** 2 for x in salary_90d_amts) / sal_cnt
            sal_std = math.sqrt(sal_var)
            sal_amt_stab = min(1.0, max(0.0, 1.0 - (sal_std / max(sal_mean, 1.0))))
        elif sal_cnt == 1:
            sal_amt_stab = 0.5
        else:
            sal_amt_stab = 0.0

        feature_dict = {
            "requested_amount_m_irr": req_amt / 1_000_000.0,
            "requested_tenor_months": req_tenor,
            "balance_asof_m_irr": balance_asof_irr / 1_000_000.0,
            "avg_balance_30d_m_irr": (avg_bal_30 if tx_count_90d > 0 else balance_asof_irr) / 1_000_000.0,
            "min_balance_30d_m_irr": (min_bal_30_val if tx_count_90d > 0 else balance_asof_irr) / 1_000_000.0,
            "liquidity_buffer_days": min(365.0, max(0.0, avg_bal_30 / daily_outflow)),
            "balance_trend_ratio": min(5.0, max(0.0, avg_bal_30 / max(avg_bal_90, income_floor))),
            "zero_balance_tx_share_30d": zero_bal_share_30,
            "inflow_30d_m_irr": inflow_30d / 1_000_000.0,
            "inflow_90d_m_irr": inflow_90d / 1_000_000.0,
            "outflow_30d_m_irr": outflow_30d / 1_000_000.0,
            "net_cashflow_margin_90d": min(1.0, max(-2.0, (inflow_90d - outflow_90d) / max(inflow_90d, income_floor))),
            "salary_regularity_score": min(1.0, max(0.0, 0.70 * sal_bucket_frac + 0.30 * sal_amt_stab)),
            "income_volatility_cv": min(3.0, max(0.0, (std_m / mean_m) if mean_m > income_floor else 1.0)),
            "declared_vs_observed_income_ratio": min(10.0, max(0.0, float(application.declared_monthly_income_irr) / observed_monthly_inflow)),
            "payday_48h_drain_ratio": min(1.0, max(0.0, (total_drain_48h / total_sal_90d) if total_sal_90d > 0.0 else 0.0)),
            "essential_spend_share_90d": min(1.0, max(0.0, essential_90d / max(outflow_90d, income_floor))),
            "atm_cash_ratio_90d": min(1.0, max(0.0, atm_90d / max(outflow_90d, income_floor))),
            "existing_debt_service_30d_m_irr": existing_debt_30d / 1_000_000.0,
            "proposed_monthly_installment_m_irr": proposed_installment / 1_000_000.0,
            "pro_forma_dstir": min(5.0, max(0.0, (existing_debt_30d + proposed_installment) / observed_monthly_inflow)),
            "bnpl_counterparty_count_30d": float(len(bnpl_cps)),
            "bnpl_recent_disbursements_14d": float(bnpl_disb_14d),
            "nsf_bounce_count_30d": float(nsf_30d),
            "nsf_bounce_count_90d": float(nsf_90d),
            "circular_flow_ratio_30d": min(1.0, max(0.0, (circular_matched_in / p2p_in_30d_irr) if p2p_in_30d_irr > 0.0 else 0.0)),
            "rapid_p2p_roundtrip_count_30d": float(rapid_roundtrip_count),
            "inflow_spike_ratio_7d_vs_90d": min(15.0, max(0.0, (inflow_7d / 7.0) / max(inflow_90d / 90.0, daily_floor))),
            "observed_history_days": observed_history_days,
            "tx_count_90d": float(tx_count_90d),
        }
        return feature_dict, pit_count
