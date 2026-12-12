"""Interactive Investor & Risk Stress-Test Dashboard for Iranian BNPL Credit Engine.

Run with:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src.adapters.base_adapter import SyntheticIranAdapter
from src.config import DEFAULT_CONFIG, EngineConfig, MacroShockPreset
from src.explainability.reason_codes import BilingualReasonCodeExplainer
from src.features.pit_features import PITFeatureStore
from src.models.limit_optimizer import LimitOptimizer
from src.models.survival_model import DiscreteSurvivalModel
from src.monitoring.drift_vintage import (
    apply_inflation_shock_to_feature_dict,
    compute_vintage_curves,
    run_portfolio_stress_test,
)
from src.rules.hard_rules import HardRulesEngine
from src.schemas import LoanApplication


st.set_page_config(
    page_title="Iran BNPL Credit Risk Engine | موتور ریسک اعتبار",
    page_icon="📊",
    layout="wide",
)


def _fmt_toman(amount_irr: float) -> str:
    toman = amount_irr / 10.0
    if abs(toman) >= 1_000_000_000:
        return f"{toman / 1_000_000_000:,.2f}B Toman ({amount_irr / 1e12:,.2f}T IRR)"
    return f"{toman / 1_000_000:,.1f}M Toman"


@st.cache_resource(show_spinner="Bootstrapping Iranian Cashflow Portfolio & Survival Model...")
def load_engine_workspace():
    cfg = DEFAULT_CONFIG
    ds = SyntheticIranAdapter(config=cfg, n_applicants=800, seed=42).load()
    feat_store = PITFeatureStore(config=cfg)
    features_df = feat_store.compute_batch(ds.applications, ds.transactions)
    model = DiscreteSurvivalModel(config=cfg)
    assert ds.outcomes is not None
    report = model.fit(features_df, ds.outcomes)
    explainer = BilingualReasonCodeExplainer(model=model, config=cfg)
    rules_engine = HardRulesEngine(config=cfg)
    optimizer = LimitOptimizer(model=model, config=cfg)
    vintage_df = compute_vintage_curves(ds.outcomes)
    return cfg, ds, features_df, model, report, explainer, rules_engine, optimizer, vintage_df


def main() -> None:
    cfg, ds, features_df, model, report, explainer, rules_engine, optimizer, vintage_df = load_engine_workspace()

    st.title("Iranian BNPL Alternative Credit & Default Risk Engine")
    st.caption(
        "Zero-Leakage PIT Cashflow Features (DuckDB + Polars) • Deterministic Fraud Rules • "
        "Monotonic LightGBM Discrete Survival + Isotonic Calibration • Dynamic Profit-Optimal Limits • Persian/English TreeSHAP"
    )

    tab1, tab2, tab3 = st.tabs([
        "1. Portfolio & Vintage Curves | نمای سبد و وینتیج",
        "2. Inflation Shock & Dynamic Limit Stress Test | تست استرس تورم",
        "3. Live Underwriting & Bilingual TreeSHAP | اعتبارسنجی لحظه‌ای",
    ])

    # ------------------------------------------------------------------ #
    # TAB 1: PORTFOLIO OVERVIEW & VINTAGE CURVES
    # ------------------------------------------------------------------ #
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Validation Loan AUC", f"{report.val_auc_loan_cumulative:.3f}")
        col2.metric("Validation KS Statistic", f"{report.val_ks_loan_cumulative:.3f}")
        col3.metric("Calibrated Brier Score", f"{report.val_brier_calibrated:.4f}")
        col4.metric(
            "Mean Val PD vs Actual",
            f"{report.predicted_mean_pd_val:.2%}",
            delta=f"Actual {report.observed_default_rate_val:.2%}",
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Censoring-Adjusted Vintage Default Curves (Kaplan-Meier)")
            v_pd = vintage_df.to_pandas()
            fig_v = px.line(
                v_pd,
                x="mob",
                y="cum_default_rate",
                color="vintage_month",
                markers=True,
                labels={"mob": "Months on Book (MOB)", "cum_default_rate": "Cumulative Default Rate", "vintage_month": "Cohort"},
            )
            fig_v.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig_v, use_container_width=True)

        with c_right:
            st.subheader("Modeled 12-Month Survival Curves by Behavioral Segment")
            seg_join = features_df.join(
                ds.applications.select(["application_id", "sim_segment"]),
                on="application_id",
                how="inner",
            )
            fig_s = go.Figure()
            for seg in ["SALARIED_PRIME", "GIG_VOLATILE", "THIN_BUFFER", "LOAN_STACKER", "WASH_TRADER"]:
                seg_rows = seg_join.filter(pl.col("sim_segment") == seg).head(40)
                if seg_rows.height == 0:
                    continue
                curves = []
                for row in seg_rows.iter_rows(named=True):
                    f_dict = {k: float(v) for k, v in row.items() if k not in ("application_id", "applicant_id", "sim_segment")}
                    c = model.predict_survival_curve(f_dict, horizon_months=12)
                    curves.append([pt.survival_prob for pt in c])
                mean_surv = np.mean(np.array(curves), axis=0)
                fig_s.add_trace(
                    go.Scatter(
                        x=list(range(1, 13)),
                        y=mean_surv,
                        mode="lines+markers",
                        name=seg,
                    )
                )
            fig_s.update_layout(
                xaxis_title="Installment Period (Month)",
                yaxis_title="Survival Probability S(t)",
                yaxis_tickformat=".0%",
            )
            st.plotly_chart(fig_s, use_container_width=True)

    # ------------------------------------------------------------------ #
    # TAB 2: MACRO INFLATION STRESS TEST & LOSS REDUCTION
    # ------------------------------------------------------------------ #
    with tab2:
        st.subheader("Iranian Macroeconomic Inflation Shock & Wage-Lag Simulator")
        sc1, sc2, sc3, sc4 = st.columns(4)
        infl_pct = sc1.slider("Annual CPI Inflation Shock (%)", min_value=35, max_value=95, value=70, step=5)
        wage_idx = sc2.slider("Nominal Wage Indexation Ratio (%)", min_value=10, max_value=100, value=35, step=5)
        unemp_haircut = sc3.slider("Real Income Disruption Haircut (%)", min_value=0, max_value=25, value=6, step=2)
        lgd_mult = sc4.slider("Stressed LGD Uplift Multiplier", min_value=1.0, max_value=1.40, value=1.15, step=0.05)

        custom_macro = MacroShockPreset(
            name="moderate_shock",
            label_en=f"Custom Shock ({infl_pct}% CPI, {wage_idx}% Wage Index)",
            label_fa="شوک سفارشی تورم",
            annual_inflation_rate=infl_pct / 100.0,
            wage_indexation_ratio=wage_idx / 100.0,
            unemployment_income_haircut=unemp_haircut / 100.0,
            lgd_uplift_multiplier=lgd_mult,
        )

        stress = run_portfolio_stress_test(
            applications_df=ds.applications,
            features_df=features_df,
            model=model,
            config=cfg,
            macro_preset=custom_macro,
            max_eval_rows=200,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Stressed Mean PD",
            f"{stress.stressed_mean_pd:.2%}",
            delta=f"+{(stress.stressed_mean_pd - stress.baseline_mean_pd):.2%} vs baseline",
            delta_color="inverse",
        )
        m2.metric(
            "Portfolio Loss Reduction (Dynamic vs Static)",
            f"{stress.stressed_loss_reduction_pct:.1f}%",
            delta=f"Saved {_fmt_toman(stress.stressed_loss_saved_irr)}",
        )
        m3.metric(
            "Stressed Approval Rate",
            f"{stress.stressed_approval_rate:.1%}",
            delta=f"{(stress.stressed_approval_rate - stress.baseline_approval_rate):.1%}",
        )
        m4.metric(
            "Score PSI Drift",
            f"{stress.score_psi:.3f}",
            delta=stress.score_drift_status.value,
            delta_color="inverse" if stress.score_drift_status.value != "GREEN" else "normal",
        )

        g1, g2 = st.columns(2)
        with g1:
            el_chart = px.bar(
                x=["Baseline Static Limit", "Baseline Dynamic Limit", "Shocked Static Limit", "Shocked Dynamic Limit"],
                y=[
                    stress.baseline_naive_el_irr / 10.0 / 1e6,
                    stress.baseline_optimized_el_irr / 10.0 / 1e6,
                    stress.stressed_naive_el_irr / 10.0 / 1e6,
                    stress.stressed_optimized_el_irr / 10.0 / 1e6,
                ],
                color=["Static", "Dynamic", "Static", "Dynamic"],
                labels={"x": "Scenario & Policy", "y": "Expected Credit Loss (Million Tomans)"},
                title="Expected Credit Loss: Naive Static Limit vs Profit-Optimal Dynamic Limit",
            )
            st.plotly_chart(el_chart, use_container_width=True)

        with g2:
            drift_rows = [
                {
                    "Feature": d.name,
                    "PSI": d.psi,
                    "Status": d.status.value,
                    "Baseline Mean": round(d.baseline_mean, 3),
                    "Stressed Mean": round(d.current_mean, 3),
                }
                for d in stress.feature_drifts
            ]
            st.markdown("**Feature & Score Population Stability Index (PSI) Under Shock**")
            st.dataframe(drift_rows, use_container_width=True)

    # ------------------------------------------------------------------ #
    # TAB 3: LIVE SCORING & BILINGUAL TREESHAP
    # ------------------------------------------------------------------ #
    with tab3:
        st.subheader("Live Applicant Risk Underwriting & Persian/English TreeSHAP")

        app_list = ds.applications.head(80).to_dicts()
        options_map = {
            f"{r['application_id']} — {r['sim_segment']} ({_fmt_toman(r['requested_amount_irr'])}, {r['requested_tenor_months']}m)": r
            for r in app_list
        }
        chosen_label = st.selectbox("Select Applicant Profile from Portfolio", list(options_map.keys()))
        chosen_app_row = options_map[chosen_label]

        feat_row = features_df.filter(pl.col("application_id") == chosen_app_row["application_id"]).row(0, named=True)
        base_pit = {k: float(v) for k, v in feat_row.items() if k not in ("application_id", "applicant_id")}

        adj1, adj2, adj3, adj4 = st.columns(4)
        req_amt_m_toman = adj1.slider(
            "Requested Ticket (M Tomans)",
            min_value=2.0,
            max_value=80.0,
            value=float(round(chosen_app_row["requested_amount_irr"] / 10.0 / 1e6, 1)),
            step=1.0,
        )
        req_tenor = adj2.select_slider("Requested Tenor (Months)", options=[3, 6, 9, 12], value=int(chosen_app_row["requested_tenor_months"]))
        circ_override = adj3.slider("Circular Flow Ratio Override", 0.0, 1.0, float(base_pit["circular_flow_ratio_30d"]), 0.05)
        apply_stress_single = adj4.checkbox("Apply Severe Stagflation Shock (85% CPI)", value=False)

        pit_live = dict(base_pit)
        pit_live["requested_amount_m_irr"] = req_amt_m_toman
        pit_live["requested_tenor_months"] = float(req_tenor)
        pit_live["circular_flow_ratio_30d"] = float(circ_override)
        if circ_override >= 0.35 and pit_live["rapid_p2p_roundtrip_count_30d"] < 2:
            pit_live["rapid_p2p_roundtrip_count_30d"] = 3.0

        app_obj = LoanApplication(
            application_id=chosen_app_row["application_id"],
            applicant_id=chosen_app_row["applicant_id"],
            application_ts=chosen_app_row["application_ts"],
            requested_amount_irr=int(req_amt_m_toman * 10.0 * 1e6),
            requested_tenor_months=int(req_tenor),
            declared_monthly_income_irr=int(chosen_app_row["declared_monthly_income_irr"]),
        )
        if apply_stress_single:
            from src.config import MACRO_PRESETS
            pit_live = apply_inflation_shock_to_feature_dict(pit_live, MACRO_PRESETS["severe_stagflation"])

        hr = rules_engine.evaluate(app_obj, pit_live)
        curve = model.predict_survival_curve(pit_live, horizon_months=12)
        rec = optimizer.optimize(app_obj, pit_live, hr, macro_preset_name="severe_stagflation" if apply_stress_single else "baseline")
        reasons = explainer.explain(pit_live, horizon_months=req_tenor, top_k=5)

        pd_req = curve[req_tenor - 1].cumulative_pd

        k1, k2, k3, k4 = st.columns(4)
        final_dec = (
            hr.recommended_action.value
            if not hr.passed and hr.recommended_action
            else ("DECLINE_RISK" if rec.recommended_limit_irr == 0 else ("APPROVE_WITH_CAP" if rec.recommended_limit_irr < app_obj.requested_amount_irr else "APPROVE"))
        )
        k1.metric("Decision", final_dec)
        k2.metric(f"Calibrated PD ({req_tenor}m)", f"{pd_req:.2%}")
        k3.metric("Recommended Limit", _fmt_toman(rec.recommended_limit_irr))
        k4.metric("Optimal Tenor & Installment", f"{rec.recommended_tenor_months}m / {_fmt_toman(rec.monthly_installment_irr)}")

        if hr.hits:
            st.warning(f"Deterministic Hard Rules Triggered ({len(hr.hits)}):")
            for hit in hr.hits:
                st.write(f"- **[{hit.rule_code}] {hit.title_en}** | **{hit.title_fa}**: {hit.description_en} / {hit.description_fa}")

        cl, cr = st.columns(2)
        with cl:
            shap_fig = go.Figure(
                go.Bar(
                    x=[r.shap_impact for r in reversed(reasons)],
                    y=[f"{r.title_en}\n({r.title_fa})" for r in reversed(reasons)],
                    orientation="h",
                    marker_color=["#d9534f" if r.shap_impact > 0 else "#2e8b57" for r in reversed(reasons)],
                )
            )
            shap_fig.update_layout(
                title="TreeSHAP Log-Odds Hazard Contributions",
                xaxis_title="SHAP Impact (+ Increases Default Hazard, - Mitigates Risk)",
            )
            st.plotly_chart(shap_fig, use_container_width=True)

        with cr:
            c_fig = go.Figure()
            c_fig.add_trace(go.Scatter(x=[p.period for p in curve], y=[p.cumulative_pd for p in curve], name="Cumulative PD", mode="lines+markers"))
            c_fig.add_trace(go.Bar(x=[p.period for p in curve], y=[p.hazard for p in curve], name="Monthly Hazard h(t)", opacity=0.45))
            c_fig.update_layout(
                title="12-Month Discrete-Time Hazard & Cumulative PD Curve",
                xaxis_title="Installment Month",
                yaxis_tickformat=".1%",
            )
            st.plotly_chart(c_fig, use_container_width=True)

        st.markdown("**Bilingual Reason Codes (English & فارسی)**")
        st.dataframe(
            [
                {
                    "Code": r.code,
                    "Direction": r.direction,
                    "SHAP": r.shap_impact,
                    "English Explanation": r.explanation_en,
                    "توضیح فارسی": r.explanation_fa,
                }
                for r in reasons
            ],
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
