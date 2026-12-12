"""Centralized configuration for credit-risk-engine.

All hyperparameters, domain constants, hard-rule policy thresholds,
inflation shock presets, survival model constraints, pricing/LGD
economics, and API latency SLAs live here — zero hardcoded magic numbers
in downstream modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "survival_bundle.joblib"
DEFAULT_AUDIT_LOG_PATH = ARTIFACTS_DIR / "underwriting_audit.jsonl"


@dataclass(frozen=True)
class SimulatorConfig:
    """Parameters for the Iranian cashflow ledger & survival simulator."""

    random_seed: int = 42
    n_applicants: int = 1200
    n_cohorts: int = 12
    cohort_start_year: int = 2025
    cohort_start_month: int = 1
    history_days: int = 120
    post_app_future_days: int = 30
    default_tenor_choices: tuple[int, ...] = (3, 6, 9, 12)
    toman_to_irr: int = 10

    # Segment sampling probabilities (sum = 1.0)
    segment_weights: dict[str, float] = field(
        default_factory=lambda: {
            "SALARIED_PRIME": 0.36,
            "GIG_VOLATILE": 0.24,
            "LOAN_STACKER": 0.16,
            "THIN_BUFFER": 0.14,
            "WASH_TRADER": 0.10,
        }
    )

    # Monthly base income ranges in IRR (150M IRR = 15M Toman; 750M IRR = 75M Toman)
    min_salary_irr: int = 140_000_000
    max_salary_irr: int = 720_000_000
    subsidy_amount_irr: int = 4_000_000  # Yaraneh benchmark per person
    nsf_fee_irr: int = 500_000

    # Circular wash-trading parameters in simulator
    wash_roundtrip_retention_min: float = 0.985
    wash_roundtrip_retention_max: float = 1.000
    wash_delay_hours_min: float = 0.5
    wash_delay_hours_max: float = 12.0

    # Baseline Iranian macro inflation (annualized)
    baseline_annual_inflation: float = 0.42
    baseline_wage_indexation: float = 0.65

    # Loan ticket sizing in simulator (IRR)
    min_requested_amount_irr: int = 30_000_000
    max_requested_amount_irr: int = 600_000_000

    # Baseline survival hazard shape across periods 1..12 (monthly conditional hazard scale)
    base_monthly_hazard: float = 0.018
    early_fpd_hump_multiplier: float = 1.55
    seasoning_decay_rate: float = 0.06
    lgd_mean: float = 0.62
    lgd_std: float = 0.15


@dataclass(frozen=True)
class FeatureConfig:
    """Point-in-time windowing and numerical stability floors."""

    windows_days: tuple[int, ...] = (7, 14, 30, 90, 180)
    low_balance_threshold_irr: int = 2_000_000
    payday_drain_hours: int = 48
    circular_match_window_hours: int = 24
    circular_amount_tolerance: float = 0.025  # +/- 2.5% roundtrip tolerance
    income_floor_irr: float = 1_000_000.0
    daily_spend_floor_irr: float = 200_000.0
    bnpl_counterparties_prefix: tuple[str, ...] = ("BNPL_", "LOAN_", "INST_")
    essential_categories: tuple[str, ...] = (
        "POS_ESSENTIAL",
        "RENT_UTILITY",
    )
    debt_service_categories: tuple[str, ...] = (
        "BNPL_REPAY",
        "LOAN_INSTALLMENT",
    )


@dataclass(frozen=True)
class HardRulesConfig:
    """Deterministic pre-ML policy & fraud rules."""

    min_observed_history_days: int = 25
    min_tx_count_90d: int = 6
    max_nsf_30d_decline: int = 2
    max_nsf_90d_decline: int = 4
    max_circular_flow_ratio_30d: float = 0.35
    min_circular_roundtrips_decline: int = 2
    max_bnpl_counterparties_30d_decline: int = 5
    max_bnpl_disbursements_14d_decline: int = 3
    max_pro_forma_dstir_decline: float = 0.85
    max_declared_to_observed_income_review: float = 3.0
    min_history_for_income_check_days: int = 45
    max_single_ticket_irr: int = 1_000_000_000  # 100M Toman hard cap


@dataclass(frozen=True)
class ModelConfig:
    """Discrete-time survival LightGBM + Isotonic calibration configuration."""

    max_horizon_months: int = 12
    train_fraction: float = 0.70
    calibration_fraction: float = 0.15
    test_fraction: float = 0.15
    random_state: int = 42
    n_cv_folds: int = 4

    # Feature order used by LightGBM & TreeSHAP
    feature_columns: tuple[str, ...] = (
        "period_t",
        "requested_amount_m_irr",
        "requested_tenor_months",
        "balance_asof_m_irr",
        "avg_balance_30d_m_irr",
        "min_balance_30d_m_irr",
        "liquidity_buffer_days",
        "balance_trend_ratio",
        "zero_balance_tx_share_30d",
        "inflow_30d_m_irr",
        "inflow_90d_m_irr",
        "outflow_30d_m_irr",
        "net_cashflow_margin_90d",
        "salary_regularity_score",
        "income_volatility_cv",
        "declared_vs_observed_income_ratio",
        "payday_48h_drain_ratio",
        "essential_spend_share_90d",
        "atm_cash_ratio_90d",
        "existing_debt_service_30d_m_irr",
        "proposed_monthly_installment_m_irr",
        "pro_forma_dstir",
        "bnpl_counterparty_count_30d",
        "bnpl_recent_disbursements_14d",
        "nsf_bounce_count_30d",
        "nsf_bounce_count_90d",
        "circular_flow_ratio_30d",
        "rapid_p2p_roundtrip_count_30d",
        "inflow_spike_ratio_7d_vs_90d",
        "observed_history_days",
        "tx_count_90d",
    )

    # Monotonic constraints aligned 1:1 with feature_columns
    # +1: higher value strictly increases or maintains default hazard
    # -1: higher value strictly decreases or maintains default hazard
    #  0: unconstrained
    monotone_constraints: dict[str, int] = field(
        default_factory=lambda: {
            "period_t": 0,
            "requested_amount_m_irr": 1,
            "requested_tenor_months": 0,
            "balance_asof_m_irr": -1,
            "avg_balance_30d_m_irr": -1,
            "min_balance_30d_m_irr": -1,
            "liquidity_buffer_days": -1,
            "balance_trend_ratio": -1,
            "zero_balance_tx_share_30d": 1,
            "inflow_30d_m_irr": -1,
            "inflow_90d_m_irr": -1,
            "outflow_30d_m_irr": 0,
            "net_cashflow_margin_90d": -1,
            "salary_regularity_score": -1,
            "income_volatility_cv": 1,
            "declared_vs_observed_income_ratio": 1,
            "payday_48h_drain_ratio": 1,
            "essential_spend_share_90d": 0,
            "atm_cash_ratio_90d": 1,
            "existing_debt_service_30d_m_irr": 1,
            "proposed_monthly_installment_m_irr": 1,
            "pro_forma_dstir": 1,
            "bnpl_counterparty_count_30d": 1,
            "bnpl_recent_disbursements_14d": 1,
            "nsf_bounce_count_30d": 1,
            "nsf_bounce_count_90d": 1,
            "circular_flow_ratio_30d": 1,
            "rapid_p2p_roundtrip_count_30d": 1,
            "inflow_spike_ratio_7d_vs_90d": 1,
            "observed_history_days": -1,
            "tx_count_90d": 0,
        }
    )

    lgbm_params: dict[str, object] = field(
        default_factory=lambda: {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.04,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 40,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "n_estimators": 220,
            "n_jobs": 1,
            "verbose": -1,
            "random_state": 42,
        }
    )


@dataclass(frozen=True)
class EconomicsConfig:
    """Pricing, loss, funding cost, and dynamic limit optimization parameters."""

    # Iranian BNPL unit economics (nominal monthly rates)
    monthly_financing_markup_rate: float = 0.021  # ~25.2% annualized APR equivalent
    merchant_mdr_rate: float = 0.045              # 4.5% merchant discount fee on origination
    monthly_cost_of_funds: float = 0.019          # ~22.8% annualized cost of capital
    origination_servicing_cost_irr: int = 1_500_000
    lgd_assumption: float = 0.62

    # Credit policy guardrails
    max_acceptable_pd_tenor: float = 0.16
    manual_review_pd_floor: float = 0.11
    max_dstir_for_approval: float = 0.65
    min_approved_limit_irr: int = 20_000_000      # 2M Toman minimum meaningful ticket
    max_approved_limit_irr: int = 800_000_000     # 80M Toman max dynamic limit
    limit_step_irr: int = 10_000_000              # 1M Toman step grid
    candidate_tenors: tuple[int, ...] = (3, 6, 9, 12)
    max_income_multiple: float = 2.5


@dataclass(frozen=True)
class MacroShockPreset:
    """Macroeconomic inflation & wage-lag scenario preset."""

    name: str
    label_en: str
    label_fa: str
    annual_inflation_rate: float
    wage_indexation_ratio: float
    unemployment_income_haircut: float
    lgd_uplift_multiplier: float


MACRO_PRESETS: dict[str, MacroShockPreset] = {
    "baseline": MacroShockPreset(
        name="baseline",
        label_en="Baseline Macro (42% CPI)",
        label_fa="سناریوی پایه (تورم ۴۲٪)",
        annual_inflation_rate=0.42,
        wage_indexation_ratio=0.75,
        unemployment_income_haircut=0.00,
        lgd_uplift_multiplier=1.00,
    ),
    "moderate_shock": MacroShockPreset(
        name="moderate_shock",
        label_en="Moderate Inflation Shock (60% CPI, Wage Lag)",
        label_fa="شوک تورمی متوسط (تورم ۶۰٪ با تأخیر تعدیل دستمزد)",
        annual_inflation_rate=0.60,
        wage_indexation_ratio=0.45,
        unemployment_income_haircut=0.04,
        lgd_uplift_multiplier=1.10,
    ),
    "severe_stagflation": MacroShockPreset(
        name="severe_stagflation",
        label_en="Severe Stagflation & FX Shock (85% CPI)",
        label_fa="شوک شدید رکود تورمی و ارزی (تورم ۸۵٪)",
        annual_inflation_rate=0.85,
        wage_indexation_ratio=0.25,
        unemployment_income_haircut=0.10,
        lgd_uplift_multiplier=1.22,
    ),
}


@dataclass(frozen=True)
class MonitoringConfig:
    """PSI drift thresholds and vintage monitoring defaults."""

    psi_bins: int = 10
    psi_amber_threshold: float = 0.10
    psi_red_threshold: float = 0.25
    min_bin_proportion: float = 1e-4


@dataclass(frozen=True)
class APIConfig:
    """FastAPI service SLA and runtime metadata."""

    model_version: str = "iran-bnpl-surv-v0.1.0"
    latency_sla_ms: float = 200.0
    max_audit_history_in_memory: int = 500
    top_reason_codes: int = 4


@dataclass(frozen=True)
class EngineConfig:
    """Top-level immutable bundle of all engine settings."""

    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    hard_rules: HardRulesConfig = field(default_factory=HardRulesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    economics: EconomicsConfig = field(default_factory=EconomicsConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    api: APIConfig = field(default_factory=APIConfig)


DEFAULT_CONFIG = EngineConfig()
