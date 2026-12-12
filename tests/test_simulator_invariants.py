"""Accounting-invariant, survival-outcome, and multi-source adapter tests."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from src.adapters.base_adapter import (
    ClientCSVAdapter,
    PublicBenchmarkAdapter,
    SyntheticIranAdapter,
)
from src.schemas import DatasetSource, TxDirection
from src.simulator.iran_cashflow_sim import IranCashflowSimulator


def test_simulator_accounting_conservation_invariants() -> None:
    """Every applicant ledger must satisfy exact Rial running-balance conservation."""
    sim = IranCashflowSimulator()
    portfolio = sim.generate(n_applicants=120, seed=101)

    txs_by_user = defaultdict(list)
    for tx in portfolio.transactions:
        txs_by_user[tx.applicant_id].append(tx)

    assert len(portfolio.applications) == 120
    assert len(portfolio.outcomes) == 120

    for app in portfolio.applications:
        uid = app.applicant_id
        opening = portfolio.opening_balances_irr[uid]
        ledger = txs_by_user[uid]
        assert len(ledger) > 0

        running = opening
        prev_ts = None
        total_credits = 0
        total_debits = 0

        for tx in ledger:
            if prev_ts is not None:
                assert tx.timestamp > prev_ts, f"Non-increasing timestamp for {uid}"
            prev_ts = tx.timestamp

            assert tx.amount_irr > 0
            if tx.direction == TxDirection.CREDIT:
                total_credits += tx.amount_irr
                running += tx.amount_irr
            else:
                total_debits += tx.amount_irr
                running -= tx.amount_irr

            assert tx.balance_after_irr == running, (
                f"Running balance mismatch for {uid} on {tx.tx_id}: "
                f"{tx.balance_after_irr} != {running}"
            )
            assert tx.balance_after_irr >= 0, f"Negative balance for {uid}: {tx.balance_after_irr}"

        expected_final = opening + total_credits - total_debits
        assert ledger[-1].balance_after_irr == expected_final


def test_simulator_survival_outcomes_and_reproducibility() -> None:
    """Survival outcomes obey horizon bounds and deterministic seeding."""
    sim = IranCashflowSimulator()
    p1 = sim.generate(n_applicants=60, seed=777)
    p2 = sim.generate(n_applicants=60, seed=777)

    assert p1.applications == p2.applications
    assert p1.outcomes == p2.outcomes
    assert len(p1.transactions) == len(p2.transactions)

    for obs in p1.outcomes:
        assert 1 <= obs.event_period <= obs.tenor_months
        if obs.event_observed:
            assert 0.2 <= obs.lgd_realized <= 0.95
        else:
            assert obs.lgd_realized == 0.0
        assert obs.first_payment_default == (obs.event_observed and obs.event_period == 1)


def test_client_csv_adapter_with_mapping_and_toman_conversion(tmp_path: Path) -> None:
    """ClientCSVAdapter maps custom columns and converts Tomans to IRR accurately."""
    apps_csv = tmp_path / "apps.csv"
    txs_csv = tmp_path / "txs.csv"
    outs_csv = tmp_path / "outs.csv"

    apps_csv.write_text(
        "app_id,cust_id,ts,amt_toman,tenor,income_toman\n"
        "A1,U1,2025-05-01T10:00:00Z,10000000,6,30000000\n",
        encoding="utf-8",
    )
    txs_csv.write_text(
        "id,cust_id,dt,dir,amt_toman,bal_toman,cat,ch,cp\n"
        "T1,U1,2025-04-01T10:00:00Z,CREDIT,30000000,35000000,SALARY,SATNA,EMP\n"
        "T2,U1,2025-04-05T10:00:00Z,DEBIT,5000000,30000000,POS_ESSENTIAL,SHAPARAK_POS,SHOP\n",
        encoding="utf-8",
    )
    outs_csv.write_text(
        "app_id,cust_id,ts,tenor,defaulted,period\n"
        "A1,U1,2025-05-01T10:00:00Z,6,false,6\n",
        encoding="utf-8",
    )

    adapter = ClientCSVAdapter(
        applications_csv=apps_csv,
        transactions_csv=txs_csv,
        outcomes_csv=outs_csv,
        app_column_map={
            "app_id": "application_id",
            "cust_id": "applicant_id",
            "ts": "application_ts",
            "amt_toman": "requested_amount_irr",
            "tenor": "requested_tenor_months",
            "income_toman": "declared_monthly_income_irr",
        },
        tx_column_map={
            "id": "tx_id",
            "cust_id": "applicant_id",
            "dt": "timestamp",
            "dir": "direction",
            "amt_toman": "amount_irr",
            "bal_toman": "balance_after_irr",
            "cat": "category",
            "ch": "channel",
            "cp": "counterparty_id",
        },
        outcome_column_map={
            "app_id": "application_id",
            "cust_id": "applicant_id",
            "ts": "application_ts",
            "tenor": "tenor_months",
            "defaulted": "event_observed",
            "period": "event_period",
        },
        currency_multiplier_to_irr=10,
    )
    ds = adapter.load()
    assert ds.source == DatasetSource.CLIENT_CSV
    assert ds.applications.row(0, named=True)["requested_amount_irr"] == 100_000_000
    assert ds.transactions.row(0, named=True)["signed_amount_irr"] == 300_000_000
    assert ds.transactions.row(1, named=True)["signed_amount_irr"] == -50_000_000


def test_public_benchmark_adapters_home_credit_and_lending_club(tmp_path: Path) -> None:
    """PublicBenchmarkAdapter cleanly converts Home Credit and LendingClub CSV samples."""
    hc_app = tmp_path / "hc_app.csv"
    hc_inst = tmp_path / "hc_inst.csv"
    hc_app.write_text(
        "SK_ID_CURR,AMT_INCOME_TOTAL,AMT_CREDIT,AMT_ANNUITY,TARGET,NAME_CONTRACT_TYPE\n"
        "100001,180000,450000,37500,0,Cash loans\n"
        "100002,90000,300000,30000,1,Revolving loans\n",
        encoding="utf-8",
    )
    hc_inst.write_text(
        "SK_ID_CURR,DAYS_ENTRY_PAYMENT,AMT_PAYMENT\n"
        "100001,-45,15000\n"
        "100002,-15,12000\n"
        "100002,10,99999\n",
        encoding="utf-8",
    )
    ds_hc = PublicBenchmarkAdapter(
        benchmark_type=DatasetSource.HOME_CREDIT,
        primary_csv=hc_app,
        installments_csv=hc_inst,
    ).load()
    assert ds_hc.applications.height == 2
    assert ds_hc.outcomes is not None and ds_hc.outcomes.height == 2
    assert ds_hc.transactions.height > 0

    lc_csv = tmp_path / "lc.csv"
    lc_csv.write_text(
        "id,annual_inc,loan_amnt,term,issue_d,loan_status,dti,purpose\n"
        "9001,84000,12000,36 months,2025-04-01,Fully Paid,14.5,debt_consolidation\n"
        "9002,42000,15000,36 months,2025-04-15,Charged Off,28.0,credit_card\n",
        encoding="utf-8",
    )
    ds_lc = PublicBenchmarkAdapter(
        benchmark_type=DatasetSource.LENDING_CLUB,
        primary_csv=lc_csv,
    ).load()
    assert ds_lc.applications.height == 2
    assert ds_lc.outcomes is not None
    assert ds_lc.outcomes.filter(ds_lc.outcomes["event_observed"]).height == 1


def test_synthetic_adapter_schema() -> None:
    ds = SyntheticIranAdapter(n_applicants=30, seed=11).load()
    assert ds.applications.height == 30
    assert ds.outcomes is not None and ds.outcomes.height == 30
    assert ds.transactions.height > 100
