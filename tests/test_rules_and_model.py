"""Tests for deterministic rules, monotonic survival calibration, limit optimization, SHAP, and PSI."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import polars as pl

from src.adapters.base_adapter import SyntheticIranAdapter
from src.config import DEFAULT_CONFIG, MACRO_PRESETS
from src.explainability.reason_codes import BilingualReasonCodeExplainer
from src.features.pit_features import PITFeatureStore
from src.models.limit_optimizer import LimitOptimizer
from src.models.survival_model import DiscreteSurvivalModel, expand_person_period
from src.monitoring.drift_vintage import (
    calculate_psi,
    compute_vintage_curves,
    run_portfolio_stress_test,
)
from src.rules.hard_rules import HardRulesEngine
from src.schemas import DecisionOutcome, LoanApplication


def _sample_clean_features() -> dict[str, float]:
    return {
        "requested_amount_m_irr": 120.0,
        "requested_tenor_months": 6.0,
        "balance_asof_m_irr": 85.0,
        "avg_balance_30d_m_irr": 90.0,
        "min_balance_30d_m_irr": 40.0,
        "liquidity_buffer_days": 18.0,
        "balance_trend_ratio": 1.05,
        "zero_balance_tx_share_30d": 0.02,
        "inflow_30d_m_irr": 240.0,
        "inflow_90d_m_irr": 720.0,
        "outflow_30d_m_irr": 170.0,
        "net_cashflow_margin_90d": 0.25,
        "salary_regularity_score": 0.95,
        "income_volatility_cv": 0.08,
        "declared_vs_observed_income_ratio": 1.05,
        "payday_48h_drain_ratio": 0.18,
        "essential_spend_share_90d": 0.55,
        "atm_cash_ratio_90d": 0.10,
        "existing_debt_service_30d_m_irr": 20.0,
        "proposed_monthly_installment_m_irr": 22.5,
        "pro_forma_dstir": 0.18,
        "bnpl_counterparty_count_30d": 1.0,
        "bnpl_recent_disbursements_14d": 0.0,
        "nsf_bounce_count_30d": 0.0,
        "nsf_bounce_count_90d": 0.0,
        "circular_flow_ratio_30d": 0.0,
        "rapid_p2p_roundtrip_count_30d": 0.0,
        "inflow_spike_ratio_7d_vs_90d": 1.0,
        "observed_history_days": 95.0,
        "tx_count_90d": 65.0,
    }


def test_hard_rules_triggers_and_bilingual_output() -> None:
    rules = HardRulesEngine()
    app = LoanApplication(
        application_id="R_TEST_1",
        applicant_id="U_TEST_1",
        application_ts=datetime(2025, 6, 1, tzinfo=timezone.utc),
        requested_amount_irr=120_000_000,
        requested_tenor_months=6,
        declared_monthly_income_irr=250_000_000,
    )

    clean = _sample_clean_features()
    res_ok = rules.evaluate(app, clean)
    assert res_ok.passed is True
    assert res_ok.hits == []

    # Circular wash trading decline
    wash = dict(clean)
    wash["circular_flow_ratio_30d"] = 0.52
    wash["rapid_p2p_roundtrip_count_30d"] = 4.0
    res_wash = rules.evaluate(app, wash)
    assert res_wash.passed is False
    assert res_wash.recommended_action == DecisionOutcome.DECLINE_HARD_RULE
    assert any(h.rule_code == "RULE_WASH_TRADING_CIRCULAR" for h in res_wash.hits)
    assert all(len(h.title_fa) > 0 and len(h.description_fa) > 0 for h in res_wash.hits)

    # Loan stacking + NSF + extreme DSTIR
    stacked = dict(clean)
    stacked["bnpl_counterparty_count_30d"] = 6.0
    stacked["nsf_bounce_count_30d"] = 2.0
    stacked["pro_forma_dstir"] = 0.92
    res_stack = rules.evaluate(app, stacked)
    codes = {h.rule_code for h in res_stack.hits}
    assert {
        "RULE_LOAN_STACKING_VELOCITY",
        "RULE_RECENT_NSF_BOUNCE",
        "RULE_EXTREME_PRO_FORMA_DSTIR",
    }.issubset(codes)

    # Income exaggeration manual review
    exag = dict(clean)
    exag["declared_vs_observed_income_ratio"] = 3.8
    res_exag = rules.evaluate(app, exag)
    assert res_exag.recommended_action == DecisionOutcome.MANUAL_REVIEW


def test_person_period_expansion_and_monotonic_survival_model() -> None:
    ds = SyntheticIranAdapter(n_applicants=320, seed=42).load()
    store = PITFeatureStore()
    feat_df = store.compute_batch(ds.applications, ds.transactions)
    assert ds.outcomes is not None

    pp = expand_person_period(feat_df, ds.outcomes, max_horizon=12)
    expected_rows = int(ds.outcomes["event_period"].clip(1, 12).sum())
    assert pp.height == expected_rows
    assert int(pp["y_event"].sum()) == int(ds.outcomes["event_observed"].sum())

    model = DiscreteSurvivalModel(config=DEFAULT_CONFIG)
    report = model.fit(feat_df, ds.outcomes)

    assert report.val_auc_loan_cumulative > 0.65
    assert 0.0 < report.val_brier_calibrated < 0.25

    # Verify exact survival monotonicity across horizons and monotonic risk features
    sample_row = feat_df.row(0, named=True)
    base_dict = {k: float(v) for k, v in sample_row.items() if k not in ("application_id", "applicant_id")}

    curve = model.predict_survival_curve(base_dict, horizon_months=12)
    assert len(curve) == 12
    for i in range(len(curve) - 1):
        assert curve[i].survival_prob >= curve[i + 1].survival_prob - 1e-12
        assert curve[i].cumulative_pd <= curve[i + 1].cumulative_pd + 1e-12

    # Perturb +1 monotonic features upward -> PD must never decrease
    base_pd_6m = curve[5].cumulative_pd
    for risk_col, bump in (
        ("pro_forma_dstir", 0.45),
        ("nsf_bounce_count_90d", 3.0),
        ("circular_flow_ratio_30d", 0.50),
        ("bnpl_counterparty_count_30d", 4.0),
    ):
        pert = dict(base_dict)
        pert[risk_col] = base_dict[risk_col] + bump
        pert_pd_6m = model.predict_survival_curve(pert, horizon_months=6)[-1].cumulative_pd
        assert pert_pd_6m >= base_pd_6m - 1e-9, f"Monotonicity (+1) violated for {risk_col}"

    # Perturb -1 protective feature upward -> PD must never increase
    prot = dict(base_dict)
    prot["liquidity_buffer_days"] = base_dict["liquidity_buffer_days"] + 25.0
    prot_pd_6m = model.predict_survival_curve(prot, horizon_months=6)[-1].cumulative_pd
    assert prot_pd_6m <= base_pd_6m + 1e-9, "Monotonicity (-1) violated for liquidity_buffer_days"


def test_limit_optimizer_shap_and_stress_monitoring() -> None:
    ds = SyntheticIranAdapter(n_applicants=320, seed=7).load()
    store = PITFeatureStore()
    feat_df = store.compute_batch(ds.applications, ds.transactions)
    assert ds.outcomes is not None

    model = DiscreteSurvivalModel()
    model.fit(feat_df, ds.outcomes)

    explainer = BilingualReasonCodeExplainer(model=model)
    optimizer = LimitOptimizer(model=model)
    rules = HardRulesEngine()

    app_row = ds.applications.row(0, named=True)
    feat_row = feat_df.filter(pl.col("application_id") == app_row["application_id"]).row(0, named=True)
    pit_dict = {k: float(v) for k, v in feat_row.items() if k not in ("application_id", "applicant_id")}

    app = LoanApplication(
        application_id=app_row["application_id"],
        applicant_id=app_row["applicant_id"],
        application_ts=app_row["application_ts"],
        requested_amount_irr=int(app_row["requested_amount_irr"]),
        requested_tenor_months=int(app_row["requested_tenor_months"]),
        declared_monthly_income_irr=int(app_row["declared_monthly_income_irr"]),
    )
    hr = rules.evaluate(app, pit_dict)
    rec = optimizer.optimize(app, pit_dict, hr)
    assert rec.recommended_limit_irr <= app.requested_amount_irr
    assert rec.expected_loss_reduction_irr >= 0.0

    reasons = explainer.explain(pit_dict, horizon_months=app.requested_tenor_months, top_k=4)
    assert len(reasons) == 4
    assert all(len(r.title_fa) > 0 and len(r.explanation_fa) > 0 for r in reasons)

    # PSI math check
    rng = np.random.default_rng(1)
    base_arr = rng.normal(0.0, 1.0, 500)
    shifted_arr = rng.normal(1.5, 1.0, 500)
    assert calculate_psi(base_arr, base_arr) < 1e-6
    assert calculate_psi(base_arr, shifted_arr) > 0.25

    # Vintage curves and inflation stress test
    vintage_df = compute_vintage_curves(ds.outcomes)
    assert vintage_df.height > 0
    assert (vintage_df["cum_default_rate"] >= 0.0).all()

    stress = run_portfolio_stress_test(
        applications_df=ds.applications,
        features_df=feat_df,
        model=model,
        macro_preset=MACRO_PRESETS["severe_stagflation"],
        max_eval_rows=100,
    )
    assert stress.stressed_mean_pd >= stress.baseline_mean_pd
    assert stress.stressed_optimized_el_irr <= stress.stressed_naive_el_irr + 1e-6
    assert stress.stressed_loss_reduction_pct >= 0.0
