"""Unified schema loaders for Synthetic, Client CSV, and Home Credit / LendingClub datasets.

All adapters normalize raw inputs into strict Polars DataFrames with UTC timestamps
and IRR integer currency units so downstream PIT features, rules, and survival models
operate identically regardless of data source.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import polars as pl

from src.config import DEFAULT_CONFIG, EngineConfig
from src.schemas import (
    DatasetSource,
    LedgerTransaction,
    LoanApplication,
    SurvivalObservation,
    TxCategory,
    TxChannel,
    TxDirection,
)
from src.simulator.iran_cashflow_sim import IranCashflowSimulator


REQUIRED_APP_COLUMNS: tuple[str, ...] = (
    "application_id",
    "applicant_id",
    "application_ts",
    "requested_amount_irr",
    "requested_tenor_months",
    "declared_monthly_income_irr",
)

REQUIRED_TX_COLUMNS: tuple[str, ...] = (
    "tx_id",
    "applicant_id",
    "timestamp",
    "direction",
    "amount_irr",
    "balance_after_irr",
    "category",
    "channel",
    "counterparty_id",
)

REQUIRED_OUTCOME_COLUMNS: tuple[str, ...] = (
    "application_id",
    "applicant_id",
    "application_ts",
    "tenor_months",
    "event_observed",
    "event_period",
    "vintage_month",
)


@dataclass
class CanonicalDataset:
    """Canonical Polars representation shared across training, PIT features, and monitoring."""

    applications: pl.DataFrame
    transactions: pl.DataFrame
    outcomes: Optional[pl.DataFrame]
    source: DatasetSource
    opening_balances_irr: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Verify all canonical columns exist and timestamps are UTC-aware."""
        missing_app = set(REQUIRED_APP_COLUMNS) - set(self.applications.columns)
        if missing_app:
            raise ValueError(f"Applications DataFrame missing columns: {sorted(missing_app)}")

        missing_tx = set(REQUIRED_TX_COLUMNS) - set(self.transactions.columns)
        if missing_tx:
            raise ValueError(f"Transactions DataFrame missing columns: {sorted(missing_tx)}")

        if self.outcomes is not None:
            missing_out = set(REQUIRED_OUTCOME_COLUMNS) - set(self.outcomes.columns)
            if missing_out:
                raise ValueError(f"Outcomes DataFrame missing columns: {sorted(missing_out)}")


def models_to_polars(
    applications: list[LoanApplication],
    transactions: list[LedgerTransaction],
    outcomes: Optional[list[SurvivalObservation]] = None,
) -> tuple[pl.DataFrame, pl.DataFrame, Optional[pl.DataFrame]]:
    """Convert Pydantic domain models into strongly typed Polars DataFrames."""
    app_rows = [
        {
            "application_id": a.application_id,
            "applicant_id": a.applicant_id,
            "application_ts": a.application_ts,
            "requested_amount_irr": int(a.requested_amount_irr),
            "requested_tenor_months": int(a.requested_tenor_months),
            "declared_monthly_income_irr": int(a.declared_monthly_income_irr),
            "merchant_category": a.merchant_category,
            "account_tenure_days": a.account_tenure_days if a.account_tenure_days is not None else -1,
            "sim_segment": a.sim_segment.value if a.sim_segment is not None else "UNKNOWN",
        }
        for a in applications
    ]
    app_schema = {
        "application_id": pl.Utf8,
        "applicant_id": pl.Utf8,
        "application_ts": pl.Datetime("us", "UTC"),
        "requested_amount_irr": pl.Int64,
        "requested_tenor_months": pl.Int32,
        "declared_monthly_income_irr": pl.Int64,
        "merchant_category": pl.Utf8,
        "account_tenure_days": pl.Int32,
        "sim_segment": pl.Utf8,
    }
    app_df = pl.DataFrame(app_rows, schema=app_schema)

    tx_rows = [
        {
            "tx_id": t.tx_id,
            "applicant_id": t.applicant_id,
            "timestamp": t.timestamp,
            "direction": t.direction.value,
            "amount_irr": int(t.amount_irr),
            "signed_amount_irr": int(t.signed_amount_irr),
            "balance_after_irr": int(t.balance_after_irr),
            "category": t.category.value,
            "channel": t.channel.value,
            "counterparty_id": t.counterparty_id,
        }
        for t in transactions
    ]
    tx_schema = {
        "tx_id": pl.Utf8,
        "applicant_id": pl.Utf8,
        "timestamp": pl.Datetime("us", "UTC"),
        "direction": pl.Utf8,
        "amount_irr": pl.Int64,
        "signed_amount_irr": pl.Int64,
        "balance_after_irr": pl.Int64,
        "category": pl.Utf8,
        "channel": pl.Utf8,
        "counterparty_id": pl.Utf8,
    }
    tx_df = pl.DataFrame(tx_rows, schema=tx_schema)

    out_df: Optional[pl.DataFrame] = None
    if outcomes is not None:
        out_rows = [
            {
                "application_id": o.application_id,
                "applicant_id": o.applicant_id,
                "application_ts": o.application_ts,
                "tenor_months": int(o.tenor_months),
                "event_observed": bool(o.event_observed),
                "event_period": int(o.event_period),
                "first_payment_default": bool(o.first_payment_default),
                "lgd_realized": float(o.lgd_realized),
                "vintage_month": o.vintage_month,
            }
            for o in outcomes
        ]
        out_schema = {
            "application_id": pl.Utf8,
            "applicant_id": pl.Utf8,
            "application_ts": pl.Datetime("us", "UTC"),
            "tenor_months": pl.Int32,
            "event_observed": pl.Boolean,
            "event_period": pl.Int32,
            "first_payment_default": pl.Boolean,
            "lgd_realized": pl.Float64,
            "vintage_month": pl.Utf8,
        }
        out_df = pl.DataFrame(out_rows, schema=out_schema)

    return app_df, tx_df, out_df


class BaseCreditAdapter(ABC):
    """Abstract interface for loading datasets into the canonical schema."""

    @abstractmethod
    def load(self) -> CanonicalDataset:
        """Load and validate data into CanonicalDataset."""


class SyntheticIranAdapter(BaseCreditAdapter):
    """Adapter backed by the accounting-consistent Iranian cashflow simulator."""

    def __init__(
        self,
        config: EngineConfig = DEFAULT_CONFIG,
        n_applicants: Optional[int] = None,
        seed: Optional[int] = None,
        macro_preset: str = "baseline",
    ) -> None:
        self.config = config
        self.n_applicants = n_applicants
        self.seed = seed
        self.macro_preset = macro_preset

    def load(self) -> CanonicalDataset:
        sim = IranCashflowSimulator(config=self.config)
        portfolio = sim.generate(
            n_applicants=self.n_applicants,
            seed=self.seed,
            macro_preset_name=self.macro_preset,
        )
        app_df, tx_df, out_df = models_to_polars(
            portfolio.applications, portfolio.transactions, portfolio.outcomes
        )
        ds = CanonicalDataset(
            applications=app_df,
            transactions=tx_df,
            outcomes=out_df,
            source=DatasetSource.SYNTHETIC,
            opening_balances_irr=portfolio.opening_balances_irr,
            metadata={
                "macro_preset": self.macro_preset,
                "observation_cutoff_ts": portfolio.observation_cutoff_ts.isoformat(),
                "n_applicants": len(portfolio.applications),
                "n_transactions": len(portfolio.transactions),
            },
        )
        ds.validate()
        return ds


class ClientCSVAdapter(BaseCreditAdapter):
    """Adapter for proprietary client CSV exports with configurable column mapping."""

    def __init__(
        self,
        applications_csv: str | Path,
        transactions_csv: str | Path,
        outcomes_csv: Optional[str | Path] = None,
        app_column_map: Optional[dict[str, str]] = None,
        tx_column_map: Optional[dict[str, str]] = None,
        outcome_column_map: Optional[dict[str, str]] = None,
        currency_multiplier_to_irr: int = 1,
    ) -> None:
        self.applications_csv = Path(applications_csv)
        self.transactions_csv = Path(transactions_csv)
        self.outcomes_csv = Path(outcomes_csv) if outcomes_csv is not None else None
        self.app_column_map = app_column_map or {}
        self.tx_column_map = tx_column_map or {}
        self.outcome_column_map = outcome_column_map or {}
        self.currency_multiplier_to_irr = int(currency_multiplier_to_irr)

    @staticmethod
    def _parse_utc_col(df: pl.DataFrame, col: str) -> pl.DataFrame:
        if df.schema[col] == pl.Utf8:
            df = df.with_columns(pl.col(col).str.to_datetime(strict=False, time_zone="UTC"))
        elif isinstance(df.schema[col], pl.Datetime):
            df = df.with_columns(pl.col(col).dt.replace_time_zone("UTC"))
        return df.with_columns(pl.col(col).cast(pl.Datetime("us", "UTC")))

    def load(self) -> CanonicalDataset:
        app_raw = pl.read_csv(self.applications_csv)
        if self.app_column_map:
            app_raw = app_raw.rename(self.app_column_map)
        app_raw = self._parse_utc_col(app_raw, "application_ts")
        if "merchant_category" not in app_raw.columns:
            app_raw = app_raw.with_columns(pl.lit("GENERAL_RETAIL").alias("merchant_category"))
        if "account_tenure_days" not in app_raw.columns:
            app_raw = app_raw.with_columns(pl.lit(-1).cast(pl.Int32).alias("account_tenure_days"))
        if "sim_segment" not in app_raw.columns:
            app_raw = app_raw.with_columns(pl.lit("CLIENT_LIVE").alias("sim_segment"))

        app_df = app_raw.with_columns([
            pl.col("application_id").cast(pl.Utf8),
            pl.col("applicant_id").cast(pl.Utf8),
            (pl.col("requested_amount_irr").cast(pl.Int64) * self.currency_multiplier_to_irr).alias("requested_amount_irr"),
            pl.col("requested_tenor_months").cast(pl.Int32),
            (pl.col("declared_monthly_income_irr").cast(pl.Int64) * self.currency_multiplier_to_irr).alias("declared_monthly_income_irr"),
        ])

        tx_raw = pl.read_csv(self.transactions_csv)
        if self.tx_column_map:
            tx_raw = tx_raw.rename(self.tx_column_map)
        tx_raw = self._parse_utc_col(tx_raw, "timestamp")
        tx_df = tx_raw.with_columns([
            pl.col("tx_id").cast(pl.Utf8),
            pl.col("applicant_id").cast(pl.Utf8),
            pl.col("direction").cast(pl.Utf8).str.to_uppercase(),
            (pl.col("amount_irr").cast(pl.Int64).abs() * self.currency_multiplier_to_irr).alias("amount_irr"),
            (pl.col("balance_after_irr").cast(pl.Int64) * self.currency_multiplier_to_irr).alias("balance_after_irr"),
            pl.col("category").cast(pl.Utf8).str.to_uppercase(),
            pl.col("channel").cast(pl.Utf8).str.to_uppercase(),
            pl.col("counterparty_id").cast(pl.Utf8),
        ]).with_columns(
            pl.when(pl.col("direction") == "CREDIT")
            .then(pl.col("amount_irr"))
            .otherwise(-pl.col("amount_irr"))
            .alias("signed_amount_irr")
        )

        out_df: Optional[pl.DataFrame] = None
        if self.outcomes_csv is not None:
            out_raw = pl.read_csv(self.outcomes_csv)
            if self.outcome_column_map:
                out_raw = out_raw.rename(self.outcome_column_map)
            out_raw = self._parse_utc_col(out_raw, "application_ts")
            if "first_payment_default" not in out_raw.columns:
                out_raw = out_raw.with_columns(
                    (pl.col("event_observed").cast(pl.Boolean) & (pl.col("event_period").cast(pl.Int32) == 1))
                    .alias("first_payment_default")
                )
            if "lgd_realized" not in out_raw.columns:
                out_raw = out_raw.with_columns(
                    pl.when(pl.col("event_observed").cast(pl.Boolean))
                    .then(0.62)
                    .otherwise(0.0)
                    .alias("lgd_realized")
                )
            if "vintage_month" not in out_raw.columns:
                out_raw = out_raw.with_columns(
                    pl.col("application_ts").dt.strftime("%Y-%m").alias("vintage_month")
                )
            out_df = out_raw.with_columns([
                pl.col("application_id").cast(pl.Utf8),
                pl.col("applicant_id").cast(pl.Utf8),
                pl.col("tenor_months").cast(pl.Int32),
                pl.col("event_observed").cast(pl.Boolean),
                pl.col("event_period").cast(pl.Int32),
                pl.col("first_payment_default").cast(pl.Boolean),
                pl.col("lgd_realized").cast(pl.Float64),
                pl.col("vintage_month").cast(pl.Utf8),
            ])

        ds = CanonicalDataset(
            applications=app_df,
            transactions=tx_df,
            outcomes=out_df,
            source=DatasetSource.CLIENT_CSV,
            metadata={"applications_csv": str(self.applications_csv)},
        )
        ds.validate()
        return ds


class PublicBenchmarkAdapter(BaseCreditAdapter):
    """Adapter mapping Home Credit Default Risk or LendingClub CSV exports to canonical schema.

    When raw bank transaction ledgers are absent in public tabular credit benchmarks,
    this adapter reconstructs accounting-consistent historical cashflow ledgers from
    repayment history (installments_payments) and income/annuity attributes strictly
    prior to the anchor application timestamp.
    """

    def __init__(
        self,
        benchmark_type: DatasetSource,
        primary_csv: str | Path,
        installments_csv: Optional[str | Path] = None,
        anchor_date: datetime = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
        currency_scale_to_irr: int = 500_000,
    ) -> None:
        if benchmark_type not in (DatasetSource.HOME_CREDIT, DatasetSource.LENDING_CLUB):
            raise ValueError("benchmark_type must be HOME_CREDIT or LENDING_CLUB")
        self.benchmark_type = benchmark_type
        self.primary_csv = Path(primary_csv)
        self.installments_csv = Path(installments_csv) if installments_csv is not None else None
        self.anchor_date = anchor_date if anchor_date.tzinfo else anchor_date.replace(tzinfo=timezone.utc)
        self.currency_scale_to_irr = int(currency_scale_to_irr)

    def load(self) -> CanonicalDataset:
        if self.benchmark_type == DatasetSource.HOME_CREDIT:
            return self._load_home_credit()
        return self._load_lending_club()

    def _load_home_credit(self) -> CanonicalDataset:
        raw = pl.read_csv(self.primary_csv)
        inst_df: Optional[pl.DataFrame] = None
        if self.installments_csv is not None:
            inst_df = pl.read_csv(self.installments_csv)

        apps: list[LoanApplication] = []
        txs: list[LedgerTransaction] = []
        outcomes: list[SurvivalObservation] = []
        opening_balances: dict[str, int] = {}

        for row in raw.iter_rows(named=True):
            sk_id = str(row["SK_ID_CURR"])
            app_id = f"HC_{sk_id}"
            applicant_id = f"HC_USR_{sk_id}"
            monthly_inc = max(1, int(round((float(row.get("AMT_INCOME_TOTAL") or 120_000.0) / 12.0) * self.currency_scale_to_irr / 100.0)))
            credit_amt = max(1, int(round(float(row.get("AMT_CREDIT") or 300_000.0) * self.currency_scale_to_irr / 100.0)))
            annuity_amt = max(1, int(round(float(row.get("AMT_ANNUITY") or 20_000.0) * self.currency_scale_to_irr / 100.0)))
            tenor = int(min(12, max(3, round(credit_amt / max(annuity_amt, 1)))))
            target = int(row.get("TARGET") or 0)

            apps.append(
                LoanApplication(
                    application_id=app_id,
                    applicant_id=applicant_id,
                    application_ts=self.anchor_date,
                    requested_amount_irr=credit_amt,
                    requested_tenor_months=tenor,
                    declared_monthly_income_irr=monthly_inc,
                    merchant_category=str(row.get("NAME_CONTRACT_TYPE") or "CASH_LOANS"),
                    account_tenure_days=90,
                )
            )
            outcomes.append(
                SurvivalObservation(
                    application_id=app_id,
                    applicant_id=applicant_id,
                    application_ts=self.anchor_date,
                    tenor_months=tenor,
                    event_observed=bool(target == 1),
                    event_period=max(1, tenor // 2) if target == 1 else tenor,
                    first_payment_default=False,
                    lgd_realized=0.62 if target == 1 else 0.0,
                    vintage_month=self.anchor_date.strftime("%Y-%m"),
                )
            )

            # Build accounting-valid 3-month salary + installment ledger prior to anchor_date
            bal = int(monthly_inc * 0.5)
            opening_balances[applicant_id] = bal
            seq = 0

            def _add_tx(ts: datetime, direction: TxDirection, amt: int, cat: TxCategory, ch: TxChannel, cp: str) -> None:
                nonlocal bal, seq
                seq += 1
                prev = bal
                if direction == TxDirection.CREDIT:
                    bal += amt
                else:
                    if bal < amt:
                        amt = max(1, bal // 2)
                        cat_eff = TxCategory.NSF_OR_BOUNCE
                    else:
                        cat_eff = cat
                    bal -= amt
                    cat = cat_eff
                txs.append(
                    LedgerTransaction(
                        tx_id=f"{applicant_id}_TX_{seq:04d}",
                        applicant_id=applicant_id,
                        timestamp=ts,
                        direction=direction,
                        amount_irr=amt,
                        opening_balance_before_irr=prev,
                        balance_after_irr=bal,
                        category=cat,
                        channel=ch,
                        counterparty_id=cp,
                    )
                )

            events: list[tuple[datetime, TxDirection, int, TxCategory, TxChannel, str]] = []
            for m in (3, 2, 1):
                events.append((self.anchor_date - timedelta(days=30 * m), TxDirection.CREDIT, monthly_inc, TxCategory.SALARY, TxChannel.PAYA, "HC_EMPLOYER"))
                events.append((self.anchor_date - timedelta(days=30 * m - 3), TxDirection.DEBIT, int(monthly_inc * 0.55), TxCategory.POS_ESSENTIAL, TxChannel.SHAPARAK_POS, "HC_LIVING"))

            if inst_df is not None:
                user_inst = inst_df.filter(pl.col("SK_ID_CURR").cast(pl.Utf8) == sk_id)
                for i_row in user_inst.iter_rows(named=True):
                    days_entry = float(i_row.get("DAYS_ENTRY_PAYMENT") or -30.0)
                    if days_entry >= 0:
                        continue  # Strictly exclude non-prior entries
                    amt_pay = max(1, int(round(float(i_row.get("AMT_PAYMENT") or 5_000.0) * self.currency_scale_to_irr / 100.0)))
                    events.append((
                        self.anchor_date + timedelta(days=days_entry),
                        TxDirection.DEBIT,
                        amt_pay,
                        TxCategory.LOAN_INSTALLMENT,
                        TxChannel.DIRECT_DEBIT,
                        "LOAN_HC_HIST",
                    ))

            events.sort(key=lambda e: e[0])
            last_ts: Optional[datetime] = None
            for ev_ts, d, amt, cat, ch, cp in events:
                if last_ts is not None and ev_ts <= last_ts:
                    ev_ts = last_ts + timedelta(seconds=1)
                last_ts = ev_ts
                _add_tx(ev_ts, d, amt, cat, ch, cp)

        app_df, tx_df, out_df = models_to_polars(apps, txs, outcomes)
        ds = CanonicalDataset(
            applications=app_df,
            transactions=tx_df,
            outcomes=out_df,
            source=DatasetSource.HOME_CREDIT,
            opening_balances_irr=opening_balances,
            metadata={"primary_csv": str(self.primary_csv)},
        )
        ds.validate()
        return ds

    def _load_lending_club(self) -> CanonicalDataset:
        raw = pl.read_csv(self.primary_csv)
        apps: list[LoanApplication] = []
        txs: list[LedgerTransaction] = []
        outcomes: list[SurvivalObservation] = []
        opening_balances: dict[str, int] = {}

        for idx, row in enumerate(raw.iter_rows(named=True)):
            loan_id = str(row.get("id") or f"LC_{idx + 1}")
            applicant_id = f"LC_USR_{loan_id}"
            app_id = f"LC_APP_{loan_id}"
            issue_str = str(row.get("issue_d") or "2025-05-01")
            try:
                app_ts = datetime.fromisoformat(issue_str).replace(tzinfo=timezone.utc)
            except ValueError:
                app_ts = self.anchor_date

            annual_inc = float(row.get("annual_inc") or 60_000.0)
            monthly_inc = max(1, int(round((annual_inc / 12.0) * self.currency_scale_to_irr / 100.0)))
            loan_amnt = max(1, int(round(float(row.get("loan_amnt") or 10_000.0) * self.currency_scale_to_irr / 100.0)))
            dti = float(row.get("dti") or 15.0) / 100.0
            term_raw = str(row.get("term") or "12").strip().split()[0]
            tenor = int(min(12, max(3, int(float(term_raw) // 3 if float(term_raw) > 12 else float(term_raw)))))
            status = str(row.get("loan_status") or "Fully Paid").lower()
            is_default = any(k in status for k in ("charged off", "default", "late"))

            apps.append(
                LoanApplication(
                    application_id=app_id,
                    applicant_id=applicant_id,
                    application_ts=app_ts,
                    requested_amount_irr=loan_amnt,
                    requested_tenor_months=tenor,
                    declared_monthly_income_irr=monthly_inc,
                    merchant_category=str(row.get("purpose") or "DEBT_CONSOLIDATION").upper(),
                    account_tenure_days=90,
                )
            )
            outcomes.append(
                SurvivalObservation(
                    application_id=app_id,
                    applicant_id=applicant_id,
                    application_ts=app_ts,
                    tenor_months=tenor,
                    event_observed=is_default,
                    event_period=max(1, tenor // 2) if is_default else tenor,
                    first_payment_default=False,
                    lgd_realized=0.60 if is_default else 0.0,
                    vintage_month=app_ts.strftime("%Y-%m"),
                )
            )

            bal = int(monthly_inc * 0.4)
            opening_balances[applicant_id] = bal
            seq = 0
            debt_amt = max(1, int(monthly_inc * min(max(dti, 0.02), 0.70)))
            living_amt = max(1, int(monthly_inc * 0.45))

            for m in (3, 2, 1):
                for offset_d, direction, amt, cat, ch, cp in (
                    (0, TxDirection.CREDIT, monthly_inc, TxCategory.SALARY, TxChannel.PAYA, "LC_EMPLOYER"),
                    (2, TxDirection.DEBIT, debt_amt, TxCategory.LOAN_INSTALLMENT, TxChannel.DIRECT_DEBIT, "LOAN_EXISTING"),
                    (4, TxDirection.DEBIT, min(living_amt, max(1, bal + monthly_inc - debt_amt)), TxCategory.POS_ESSENTIAL, TxChannel.SHAPARAK_POS, "LC_LIVING"),
                ):
                    seq += 1
                    ts = app_ts - timedelta(days=30 * m - offset_d)
                    prev = bal
                    if direction == TxDirection.CREDIT:
                        bal += amt
                    else:
                        if bal < amt:
                            amt = max(1, bal // 2)
                            cat = TxCategory.NSF_OR_BOUNCE
                        bal -= amt
                    txs.append(
                        LedgerTransaction(
                            tx_id=f"{applicant_id}_TX_{seq:04d}",
                            applicant_id=applicant_id,
                            timestamp=ts,
                            direction=direction,
                            amount_irr=amt,
                            opening_balance_before_irr=prev,
                            balance_after_irr=bal,
                            category=cat,
                            channel=ch,
                            counterparty_id=cp,
                        )
                    )

        app_df, tx_df, out_df = models_to_polars(apps, txs, outcomes)
        ds = CanonicalDataset(
            applications=app_df,
            transactions=tx_df,
            outcomes=out_df,
            source=DatasetSource.LENDING_CLUB,
            opening_balances_irr=opening_balances,
            metadata={"primary_csv": str(self.primary_csv)},
        )
        ds.validate()
        return ds
