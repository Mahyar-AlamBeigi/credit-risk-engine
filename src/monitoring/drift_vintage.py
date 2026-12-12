"""Portfolio monitoring: Population Stability Index (PSI), Kaplan-Meier vintage curves,
and Iranian macroeconomic inflation shock stress testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
import polars as pl

from src.config import DEFAULT_CONFIG, EngineConfig, MACRO_PRESETS, MacroShockPreset
from src.models.limit_optimizer import LimitOptimizer
from src.models.survival_model import DiscreteSurvivalModel
from src.rules.hard_rules import HardRulesEngine
from src.schemas import DriftStatus, LoanApplication


@dataclass(frozen=True)
class FeatureDriftItem:
    """PSI drift status for a single feature or score distribution."""

    name: str
    psi: float
    status: DriftStatus
    baseline_mean: float
    current_mean: float


@dataclass(frozen=True)
class PortfolioStressSummary:
    """Comparison of Baseline vs Inflation-Shocked portfolio loss & dynamic limit savings."""

    macro_name: str
    annual_inflation_rate: float
    wage_indexation_ratio: float
    n_applications: int
    baseline_mean_pd: float
    stressed_mean_pd: float
    baseline_approval_rate: float
    stressed_approval_rate: float
    baseline_naive_el_irr: float
    baseline_optimized_el_irr: float
    stressed_naive_el_irr: float
    stressed_optimized_el_irr: float
    stressed_loss_reduction_pct: float
    stressed_loss_saved_irr: float
    stressed_expected_profit_irr: float
    score_psi: float
    score_drift_status: DriftStatus
    feature_drifts: list[FeatureDriftItem]


def classify_psi(psi: float, config: EngineConfig = DEFAULT_CONFIG) -> DriftStatus:
    """Classify PSI value into GREEN / AMBER / RED monitoring status."""
    if psi >= config.monitoring.psi_red_threshold:
        return DriftStatus.RED
    if psi >= config.monitoring.psi_amber_threshold:
        return DriftStatus.AMBER
    return DriftStatus.GREEN


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index between baseline (`expected`) and `actual` arrays."""
    exp_clean = np.asarray(expected, dtype=np.float64)
    act_clean = np.asarray(actual, dtype=np.float64)
    exp_clean = exp_clean[np.isfinite(exp_clean)]
    act_clean = act_clean[np.isfinite(act_clean)]

    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(exp_clean, quantiles)
    edges = np.unique(edges)

    if len(edges) < 2:
        return 0.0

    # Expand outer edges so extreme values fall into end bins cleanly
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp_clean)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act_clean)), eps, None)

    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def compute_feature_drift_report(
    baseline_df: pl.DataFrame,
    current_df: pl.DataFrame,
    baseline_scores: np.ndarray | None = None,
    current_scores: np.ndarray | None = None,
    columns: list[str] | None = None,
    config: EngineConfig = DEFAULT_CONFIG,
) -> list[FeatureDriftItem]:
    """Compute PSI drift report across model scores and behavioral features."""
    mon_cfg = config.monitoring
    items: list[FeatureDriftItem] = []

    if baseline_scores is not None and current_scores is not None:
        psi_s = calculate_psi(
            baseline_scores,
            current_scores,
            n_bins=mon_cfg.psi_bins,
            eps=mon_cfg.min_bin_proportion,
        )
        items.append(
            FeatureDriftItem(
                name="calibrated_pd_score",
                psi=round(psi_s, 5),
                status=classify_psi(psi_s, config),
                baseline_mean=float(np.mean(baseline_scores)) if len(baseline_scores) else 0.0,
                current_mean=float(np.mean(current_scores)) if len(current_scores) else 0.0,
            )
        )

    target_cols = columns if columns is not None else [
        c for c in baseline_df.columns
        if c in current_df.columns and c not in ("application_id", "applicant_id")
    ]
    for col in target_cols:
        exp_arr = baseline_df.get_column(col).to_numpy().astype(np.float64)
        act_arr = current_df.get_column(col).to_numpy().astype(np.float64)
        psi_val = calculate_psi(
            exp_arr,
            act_arr,
            n_bins=mon_cfg.psi_bins,
            eps=mon_cfg.min_bin_proportion,
        )
        items.append(
            FeatureDriftItem(
                name=col,
                psi=round(psi_val, 5),
                status=classify_psi(psi_val, config),
                baseline_mean=float(np.nanmean(exp_arr)) if len(exp_arr) else 0.0,
                current_mean=float(np.nanmean(act_arr)) if len(act_arr) else 0.0,
            )
        )
    items.sort(key=lambda x: x.psi, reverse=True)
    return items


def compute_vintage_curves(outcomes_df: pl.DataFrame) -> pl.DataFrame:
    """Compute censoring-adjusted Kaplan-Meier cumulative default curves by vintage_month."""
    if outcomes_df.height == 0:
        return pl.DataFrame(
            schema={
                "vintage_month": pl.Utf8,
                "mob": pl.Int32,
                "n_at_risk": pl.Int32,
                "n_defaults": pl.Int32,
                "period_hazard": pl.Float64,
                "cum_default_rate": pl.Float64,
            }
        )

    vintages = sorted(outcomes_df.get_column("vintage_month").unique().to_list())
    rows: list[dict[str, object]] = []
    for vintage in vintages:
        sub = outcomes_df.filter(pl.col("vintage_month") == vintage)
        max_mob = int(sub.get_column("event_period").max())
        survival = 1.0
        for mob in range(1, max_mob + 1):
            at_risk_df = sub.filter(pl.col("event_period") >= mob)
            n_at_risk = at_risk_df.height
            if n_at_risk == 0:
                break
            n_def = at_risk_df.filter(
                pl.col("event_observed") & (pl.col("event_period") == mob)
            ).height
            hazard = float(n_def) / float(n_at_risk)
            survival *= (1.0 - hazard)
            rows.append({
                "vintage_month": vintage,
                "mob": mob,
                "n_at_risk": n_at_risk,
                "n_defaults": n_def,
                "period_hazard": round(hazard, 5),
                "cum_default_rate": round(1.0 - survival, 5),
            })

    return pl.DataFrame(rows)


def _shock_multipliers(
    macro: MacroShockPreset,
    baseline_macro: MacroShockPreset,
) -> tuple[float, float, float]:
    """Compute (expense_mult, income_mult, real_compression) from macro shock parameters."""
    cpi_delta = max(0.0, macro.annual_inflation_rate - baseline_macro.annual_inflation_rate)
    # 6-month average BNPL exposure window reprices expenses rapidly while nominal wages lag
    expense_mult = 1.0 + 0.55 * cpi_delta
    income_mult = max(
        0.45,
        (1.0 + 0.55 * cpi_delta * macro.wage_indexation_ratio) * (1.0 - macro.unemployment_income_haircut),
    )
    real_compression = expense_mult / income_mult
    return expense_mult, income_mult, real_compression


def apply_inflation_shock_to_feature_dict(
    pit_features: Mapping[str, float],
    macro: MacroShockPreset,
    baseline_macro: MacroShockPreset = MACRO_PRESETS["baseline"],
) -> dict[str, float]:
    """Apply macroeconomic inflation & wage-lag compression to a single PIT feature dict."""
    exp_mult, inc_mult, real_comp = _shock_multipliers(macro, baseline_macro)
    out = dict(pit_features)
    if abs(real_comp - 1.0) < 1e-9 and abs(exp_mult - 1.0) < 1e-9:
        return out

    bal_erosion = math.sqrt(max(real_comp, 1.0))
    out["outflow_30d_m_irr"] = float(out.get("outflow_30d_m_irr", 0.0)) * exp_mult
    out["inflow_30d_m_irr"] = float(out.get("inflow_30d_m_irr", 0.0)) * inc_mult
    out["inflow_90d_m_irr"] = float(out.get("inflow_90d_m_irr", 0.0)) * inc_mult
    out["liquidity_buffer_days"] = float(np.clip(out.get("liquidity_buffer_days", 0.0) / exp_mult, 0.0, 365.0))
    out["balance_asof_m_irr"] = float(out.get("balance_asof_m_irr", 0.0)) / bal_erosion
    out["avg_balance_30d_m_irr"] = float(out.get("avg_balance_30d_m_irr", 0.0)) / bal_erosion
    out["min_balance_30d_m_irr"] = float(out.get("min_balance_30d_m_irr", 0.0)) / bal_erosion
    margin = float(out.get("net_cashflow_margin_90d", 0.0))
    out["net_cashflow_margin_90d"] = float(np.clip(1.0 - (1.0 - margin) * real_comp, -2.0, 1.0))
    out["pro_forma_dstir"] = float(np.clip(out.get("pro_forma_dstir", 0.0) * real_comp, 0.0, 5.0))
    drain_bump = 0.20 * max(0.0, real_comp - 1.0)
    out["payday_48h_drain_ratio"] = float(np.clip(out.get("payday_48h_drain_ratio", 0.0) + drain_bump, 0.0, 1.0))
    zero_bump = 0.15 * max(0.0, real_comp - 1.0)
    out["zero_balance_tx_share_30d"] = float(np.clip(out.get("zero_balance_tx_share_30d", 0.0) + zero_bump, 0.0, 1.0))
    return out


def apply_inflation_shock_to_features(
    features_df: pl.DataFrame,
    macro: MacroShockPreset,
    baseline_macro: MacroShockPreset = MACRO_PRESETS["baseline"],
) -> pl.DataFrame:
    """Vectorized macroeconomic inflation & wage-lag shock transformation on Polars features."""
    exp_mult, inc_mult, real_comp = _shock_multipliers(macro, baseline_macro)
    if abs(real_comp - 1.0) < 1e-9 and abs(exp_mult - 1.0) < 1e-9:
        return features_df

    bal_erosion = math.sqrt(max(real_comp, 1.0))
    drain_bump = 0.20 * max(0.0, real_comp - 1.0)
    zero_bump = 0.15 * max(0.0, real_comp - 1.0)

    return features_df.with_columns([
        (pl.col("outflow_30d_m_irr") * exp_mult).alias("outflow_30d_m_irr"),
        (pl.col("inflow_30d_m_irr") * inc_mult).alias("inflow_30d_m_irr"),
        (pl.col("inflow_90d_m_irr") * inc_mult).alias("inflow_90d_m_irr"),
        (pl.col("liquidity_buffer_days") / exp_mult).clip(0.0, 365.0).alias("liquidity_buffer_days"),
        (pl.col("balance_asof_m_irr") / bal_erosion).alias("balance_asof_m_irr"),
        (pl.col("avg_balance_30d_m_irr") / bal_erosion).alias("avg_balance_30d_m_irr"),
        (pl.col("min_balance_30d_m_irr") / bal_erosion).alias("min_balance_30d_m_irr"),
        (1.0 - (1.0 - pl.col("net_cashflow_margin_90d")) * real_comp).clip(-2.0, 1.0).alias("net_cashflow_margin_90d"),
        (pl.col("pro_forma_dstir") * real_comp).clip(0.0, 5.0).alias("pro_forma_dstir"),
        (pl.col("payday_48h_drain_ratio") + drain_bump).clip(0.0, 1.0).alias("payday_48h_drain_ratio"),
        (pl.col("zero_balance_tx_share_30d") + zero_bump).clip(0.0, 1.0).alias("zero_balance_tx_share_30d"),
    ])


def run_portfolio_stress_test(
    applications_df: pl.DataFrame,
    features_df: pl.DataFrame,
    model: DiscreteSurvivalModel,
    config: EngineConfig = DEFAULT_CONFIG,
    macro_preset: MacroShockPreset | None = None,
    max_eval_rows: int = 300,
) -> PortfolioStressSummary:
    """Compare Baseline vs Inflation-Shocked portfolio loss & Dynamic Limit loss reduction."""
    macro = macro_preset if macro_preset is not None else MACRO_PRESETS["moderate_shock"]

    # Subsample consistently for responsive UI stress-testing
    n_eval = min(features_df.height, max_eval_rows)
    eval_feat = features_df.head(n_eval)
    eval_apps = applications_df.join(eval_feat.select("application_id"), on="application_id", how="inner")

    stressed_feat = apply_inflation_shock_to_features(eval_feat, macro=macro)

    base_pds = model.predict_cumulative_pd_batch(eval_feat, horizon_col="requested_tenor_months")
    stress_pds = model.predict_cumulative_pd_batch(stressed_feat, horizon_col="requested_tenor_months")

    rules_engine = HardRulesEngine(config=config)
    optimizer = LimitOptimizer(model=model, config=config)

    app_lookup = {row["application_id"]: row for row in eval_apps.iter_rows(named=True)}

    base_naive_el = 0.0
    base_opt_el = 0.0
    base_approved = 0

    stress_naive_el = 0.0
    stress_opt_el = 0.0
    stress_profit = 0.0
    stress_approved = 0

    for base_row, stress_row in zip(eval_feat.iter_rows(named=True), stressed_feat.iter_rows(named=True)):
        app_row = app_lookup[base_row["application_id"]]
        app_model = LoanApplication(
            application_id=app_row["application_id"],
            applicant_id=app_row["applicant_id"],
            application_ts=app_row["application_ts"],
            requested_amount_irr=int(app_row["requested_amount_irr"]),
            requested_tenor_months=int(app_row["requested_tenor_months"]),
            declared_monthly_income_irr=int(app_row["declared_monthly_income_irr"]),
            merchant_category=str(app_row.get("merchant_category") or "RETAIL"),
        )
        base_dict = {k: float(v) for k, v in base_row.items() if k not in ("application_id", "applicant_id")}
        stress_dict = {k: float(v) for k, v in stress_row.items() if k not in ("application_id", "applicant_id")}

        hr_base = rules_engine.evaluate(app_model, base_dict)
        rec_base = optimizer.optimize(app_model, base_dict, hr_base, macro_preset_name="baseline")
        base_naive_el += rec_base.naive_full_ticket_el_irr
        base_opt_el += rec_base.expected_loss_irr
        if rec_base.recommended_limit_irr > 0:
            base_approved += 1

        hr_stress = rules_engine.evaluate(app_model, stress_dict)
        rec_stress = optimizer.optimize(
            app_model,
            stress_dict,
            hr_stress,
            macro_preset=macro,
        )
        stress_naive_el += rec_stress.naive_full_ticket_el_irr
        stress_opt_el += rec_stress.expected_loss_irr
        stress_profit += rec_stress.expected_profit_irr
        if rec_stress.recommended_limit_irr > 0:
            stress_approved += 1

    drifts = compute_feature_drift_report(
        baseline_df=eval_feat,
        current_df=stressed_feat,
        baseline_scores=base_pds,
        current_scores=stress_pds,
        columns=[
            "pro_forma_dstir",
            "liquidity_buffer_days",
            "net_cashflow_margin_90d",
            "payday_48h_drain_ratio",
            "avg_balance_30d_m_irr",
        ],
        config=config,
    )
    score_item = next((d for d in drifts if d.name == "calibrated_pd_score"), None)
    score_psi = score_item.psi if score_item is not None else 0.0
    score_status = score_item.status if score_item is not None else DriftStatus.GREEN

    loss_saved = max(0.0, stress_naive_el - stress_opt_el)
    loss_red_pct = (loss_saved / stress_naive_el * 100.0) if stress_naive_el > 0 else 0.0

    return PortfolioStressSummary(
        macro_name=macro.label_en,
        annual_inflation_rate=macro.annual_inflation_rate,
        wage_indexation_ratio=macro.wage_indexation_ratio,
        n_applications=n_eval,
        baseline_mean_pd=float(np.mean(base_pds)) if len(base_pds) else 0.0,
        stressed_mean_pd=float(np.mean(stress_pds)) if len(stress_pds) else 0.0,
        baseline_approval_rate=base_approved / max(1, n_eval),
        stressed_approval_rate=stress_approved / max(1, n_eval),
        baseline_naive_el_irr=base_naive_el,
        baseline_optimized_el_irr=base_opt_el,
        stressed_naive_el_irr=stress_naive_el,
        stressed_optimized_el_irr=stress_opt_el,
        stressed_loss_reduction_pct=loss_red_pct,
        stressed_loss_saved_irr=loss_saved,
        stressed_expected_profit_irr=stress_profit,
        score_psi=score_psi,
        score_drift_status=score_status,
        feature_drifts=drifts,
    )
