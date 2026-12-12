"""Strict zero-leakage Point-in-Time (ASOF) and offline/online parity tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from src.adapters.base_adapter import SyntheticIranAdapter, models_to_polars
from src.features.pit_features import PITFeatureStore, STATIC_FEATURE_COLUMNS
from src.schemas import (
    LedgerTransaction,
    LoanApplication,
    TxCategory,
    TxChannel,
    TxDirection,
)


def test_adversarial_future_mutation_zero_leakage() -> None:
    """Mutating or injecting transactions strictly after application_ts must leave ALL features identical."""
    ds = SyntheticIranAdapter(n_applicants=25, seed=2025).load()
    store = PITFeatureStore()

    base_feats = store.compute_batch(ds.applications, ds.transactions)

    # Inject massive future wash-trading, NSF bounces, and giant salary credits at +1us and +3d
    poison_rows = []
    for i, app_row in enumerate(ds.applications.iter_rows(named=True)):
        app_ts = app_row["application_ts"]
        uid = app_row["applicant_id"]
        for delta, cat, direction, amt in (
            (timedelta(microseconds=1), TxCategory.NSF_OR_BOUNCE, TxDirection.DEBIT, 5_000_000),
            (timedelta(seconds=1), TxCategory.P2P_IN, TxDirection.CREDIT, 900_000_000),
            (timedelta(hours=2), TxCategory.P2P_OUT, TxDirection.DEBIT, 900_000_000),
            (timedelta(days=5), TxCategory.SALARY, TxDirection.CREDIT, 1_500_000_000),
        ):
            poison_rows.append({
                "tx_id": f"POISON_{i}_{cat.value}",
                "applicant_id": uid,
                "timestamp": app_ts + delta,
                "direction": direction.value,
                "amount_irr": amt,
                "signed_amount_irr": amt if direction == TxDirection.CREDIT else -amt,
                "balance_after_irr": 999_999_999,
                "category": cat.value,
                "channel": TxChannel.INTERNAL.value,
                "counterparty_id": "BNPL_FUTURE_STACK",
            })

    poison_df = pl.DataFrame(poison_rows, schema=ds.transactions.schema)
    corrupted_txs = pl.concat([ds.transactions, poison_df])

    mutated_feats = store.compute_batch(ds.applications, corrupted_txs)

    base_sorted = base_feats.sort("application_id")
    mut_sorted = mutated_feats.sort("application_id")
    assert base_sorted["application_id"].to_list() == mut_sorted["application_id"].to_list()

    for col in STATIC_FEATURE_COLUMNS:
        a = base_sorted.get_column(col).to_numpy()
        b = mut_sorted.get_column(col).to_numpy()
        assert np.allclose(a, b, atol=1e-9), f"Leakage detected in feature '{col}'!"


def test_exact_boundary_timestamp_inclusion_and_exclusion() -> None:
    """Transactions at tx.timestamp == application_ts are included; +1ms is excluded."""
    app_ts = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    app = LoanApplication(
        application_id="BND_APP_1",
        applicant_id="BND_USR_1",
        application_ts=app_ts,
        requested_amount_irr=50_000_000,
        requested_tenor_months=6,
        declared_monthly_income_irr=120_000_000,
    )
    tx_prior = LedgerTransaction(
        tx_id="T_PRIOR",
        applicant_id="BND_USR_1",
        timestamp=app_ts - timedelta(days=30),
        direction=TxDirection.CREDIT,
        amount_irr=100_000_000,
        opening_balance_before_irr=0,
        balance_after_irr=100_000_000,
        category=TxCategory.SALARY,
        channel=TxChannel.SATNA,
        counterparty_id="EMP",
    )
    tx_exact = LedgerTransaction(
        tx_id="T_EXACT",
        applicant_id="BND_USR_1",
        timestamp=app_ts,
        direction=TxDirection.DEBIT,
        amount_irr=25_000_000,
        opening_balance_before_irr=100_000_000,
        balance_after_irr=75_000_000,
        category=TxCategory.POS_ESSENTIAL,
        channel=TxChannel.SHAPARAK_POS,
        counterparty_id="SHOP",
    )
    tx_future = LedgerTransaction(
        tx_id="T_FUTURE_1MS",
        applicant_id="BND_USR_1",
        timestamp=app_ts + timedelta(milliseconds=1),
        direction=TxDirection.DEBIT,
        amount_irr=70_000_000,
        opening_balance_before_irr=75_000_000,
        balance_after_irr=5_000_000,
        category=TxCategory.NSF_OR_BOUNCE,
        channel=TxChannel.INTERNAL,
        counterparty_id="BNPL_X",
    )

    store = PITFeatureStore()
    feats, pit_count = store.compute_single(app, [tx_prior, tx_exact, tx_future])
    assert pit_count == 2
    assert feats["balance_asof_m_irr"] == 75.0
    assert feats["nsf_bounce_count_30d"] == 0.0
    assert feats["tx_count_90d"] == 2.0


def test_offline_batch_online_single_parity() -> None:
    """Offline DuckDB/Polars batch features must match online compute_single bit-for-bit."""
    ds = SyntheticIranAdapter(n_applicants=15, seed=99).load()
    store = PITFeatureStore()
    batch_df = store.compute_batch(ds.applications, ds.transactions)

    app_lookup = {
        r["application_id"]: LoanApplication(
            application_id=r["application_id"],
            applicant_id=r["applicant_id"],
            application_ts=r["application_ts"],
            requested_amount_irr=int(r["requested_amount_irr"]),
            requested_tenor_months=int(r["requested_tenor_months"]),
            declared_monthly_income_irr=int(r["declared_monthly_income_irr"]),
        )
        for r in ds.applications.iter_rows(named=True)
    }

    for row in batch_df.iter_rows(named=True):
        app = app_lookup[row["application_id"]]
        user_tx_rows = ds.transactions.filter(pl.col("applicant_id") == app.applicant_id).to_dicts()
        tx_models = [
            LedgerTransaction(
                tx_id=t["tx_id"],
                applicant_id=t["applicant_id"],
                timestamp=t["timestamp"],
                direction=TxDirection(t["direction"]),
                amount_irr=int(t["amount_irr"]),
                balance_after_irr=int(t["balance_after_irr"]),
                category=TxCategory(t["category"]),
                channel=TxChannel(t["channel"]),
                counterparty_id=t["counterparty_id"],
            )
            for t in user_tx_rows
        ]
        single_feats, _ = store.compute_single(app, tx_models)
        for col in STATIC_FEATURE_COLUMNS:
            assert np.isclose(float(row[col]), single_feats[col], atol=1e-9), f"Parity mismatch on {col}"


def test_empty_ledger_is_finite_and_safe() -> None:
    """Applicant with zero transactions returns finite numeric values without NaN/Inf."""
    app = LoanApplication(
        application_id="EMPTY_1",
        applicant_id="USR_EMPTY",
        application_ts=datetime(2025, 6, 1, tzinfo=timezone.utc),
        requested_amount_irr=40_000_000,
        requested_tenor_months=6,
        declared_monthly_income_irr=100_000_000,
    )
    store = PITFeatureStore()
    feats, count = store.compute_single(app, [])
    assert count == 0
    assert feats["observed_history_days"] == 0.0
    assert all(np.isfinite(v) for v in feats.values())


def test_repeat_applicant_pit_isolation_across_applications() -> None:
    """Two applications by the same applicant at t1 < t2 never share future events into t1."""
    t1 = datetime(2025, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    apps = [
        LoanApplication(
            application_id="REPEAT_1",
            applicant_id="SAME_USR",
            application_ts=t1,
            requested_amount_irr=50_000_000,
            requested_tenor_months=6,
            declared_monthly_income_irr=150_000_000,
        ),
        LoanApplication(
            application_id="REPEAT_2",
            applicant_id="SAME_USR",
            application_ts=t2,
            requested_amount_irr=50_000_000,
            requested_tenor_months=6,
            declared_monthly_income_irr=150_000_000,
        ),
    ]
    txs = [
        LedgerTransaction(
            tx_id="S1",
            applicant_id="SAME_USR",
            timestamp=t1 - timedelta(days=10),
            direction=TxDirection.CREDIT,
            amount_irr=150_000_000,
            opening_balance_before_irr=0,
            balance_after_irr=150_000_000,
            category=TxCategory.SALARY,
            channel=TxChannel.SATNA,
            counterparty_id="EMP",
        ),
        LedgerTransaction(
            tx_id="S2_BETWEEN",
            applicant_id="SAME_USR",
            timestamp=t1 + timedelta(days=15),
            direction=TxDirection.DEBIT,
            amount_irr=500_000,
            opening_balance_before_irr=150_000_000,
            balance_after_irr=149_500_000,
            category=TxCategory.NSF_OR_BOUNCE,
            channel=TxChannel.INTERNAL,
            counterparty_id="BNPL_LATE",
        ),
    ]
    app_df, tx_df, _ = models_to_polars(apps, txs, None)
    store = PITFeatureStore()
    feats = store.compute_batch(app_df, tx_df).sort("application_id")
    r1 = feats.row(0, named=True)
    r2 = feats.row(1, named=True)

    assert r1["nsf_bounce_count_90d"] == 0.0
    assert r1["balance_asof_m_irr"] == 150.0
    assert r2["nsf_bounce_count_90d"] == 1.0
    assert r2["balance_asof_m_irr"] == 149.5
