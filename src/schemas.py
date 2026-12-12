"""Strict Pydantic v2 domain schemas for transactions, applications, survival outputs, and API I/O."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes to UTC and convert aware datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class TxDirection(str, Enum):
    CREDIT = "CREDIT"
    DEBIT = "DEBIT"


class TxCategory(str, Enum):
    SALARY = "SALARY"
    SUBSIDY = "SUBSIDY"
    P2P_IN = "P2P_IN"
    P2P_OUT = "P2P_OUT"
    POS_ESSENTIAL = "POS_ESSENTIAL"
    POS_DISCRETIONARY = "POS_DISCRETIONARY"
    RENT_UTILITY = "RENT_UTILITY"
    BNPL_REPAY = "BNPL_REPAY"
    LOAN_INSTALLMENT = "LOAN_INSTALLMENT"
    BNPL_DISBURSEMENT = "BNPL_DISBURSEMENT"
    ATM_CASH = "ATM_CASH"
    NSF_OR_BOUNCE = "NSF_OR_BOUNCE"
    FEE = "FEE"


class TxChannel(str, Enum):
    PAYA = "PAYA"
    SATNA = "SATNA"
    CARD_TO_CARD = "CARD_TO_CARD"
    SHAPARAK_POS = "SHAPARAK_POS"
    DIRECT_DEBIT = "DIRECT_DEBIT"
    INTERNAL = "INTERNAL"
    ATM = "ATM"


class ApplicantSegment(str, Enum):
    SALARIED_PRIME = "SALARIED_PRIME"
    GIG_VOLATILE = "GIG_VOLATILE"
    LOAN_STACKER = "LOAN_STACKER"
    THIN_BUFFER = "THIN_BUFFER"
    WASH_TRADER = "WASH_TRADER"


class DecisionOutcome(str, Enum):
    APPROVE = "APPROVE"
    APPROVE_WITH_CAP = "APPROVE_WITH_CAP"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    DECLINE_HARD_RULE = "DECLINE_HARD_RULE"
    DECLINE_RISK = "DECLINE_RISK"


class DatasetSource(str, Enum):
    SYNTHETIC = "SYNTHETIC"
    CLIENT_CSV = "CLIENT_CSV"
    HOME_CREDIT = "HOME_CREDIT"
    LENDING_CLUB = "LENDING_CLUB"


class DriftStatus(str, Enum):
    GREEN = "GREEN"
    AMBER = "AMBER"
    RED = "RED"


class LedgerTransaction(BaseModel):
    """Single accounting-valid bank/wallet ledger transaction in IRR."""

    model_config = ConfigDict(frozen=True)

    tx_id: str = Field(..., min_length=1)
    applicant_id: str = Field(..., min_length=1)
    timestamp: datetime
    direction: TxDirection
    amount_irr: int = Field(..., gt=0, description="Positive transaction amount in IRR.")
    balance_after_irr: int = Field(..., description="Account balance immediately after this tx.")
    category: TxCategory
    channel: TxChannel
    counterparty_id: str = Field(..., min_length=1)
    opening_balance_before_irr: Optional[int] = Field(
        default=None,
        description="Optional balance immediately before this tx for audit checks.",
    )
    notes: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def _normalize_timestamp(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @property
    def signed_amount_irr(self) -> int:
        return self.amount_irr if self.direction == TxDirection.CREDIT else -self.amount_irr

    @model_validator(mode="after")
    def _validate_accounting_if_opening_present(self) -> LedgerTransaction:
        if self.opening_balance_before_irr is not None:
            expected = self.opening_balance_before_irr + self.signed_amount_irr
            if expected != self.balance_after_irr:
                raise ValueError(
                    f"Accounting mismatch on tx {self.tx_id}: "
                    f"opening({self.opening_balance_before_irr}) + signed({self.signed_amount_irr}) "
                    f"!= balance_after({self.balance_after_irr})"
                )
        return self


class LoanApplication(BaseModel):
    """BNPL or installment-loan application evaluated strictly at application_ts."""

    model_config = ConfigDict(frozen=True)

    application_id: str = Field(..., min_length=1)
    applicant_id: str = Field(..., min_length=1)
    application_ts: datetime
    requested_amount_irr: int = Field(..., gt=0)
    requested_tenor_months: int = Field(..., ge=1, le=24)
    declared_monthly_income_irr: int = Field(..., ge=0)
    merchant_category: str = Field(default="ELECTRONICS_AND_RETAIL", min_length=1)
    account_tenure_days: Optional[int] = Field(default=None, ge=0)
    sim_segment: Optional[ApplicantSegment] = Field(
        default=None,
        description="Diagnostic ground-truth simulator segment; never used as a model feature.",
    )

    @field_validator("application_ts")
    @classmethod
    def _normalize_app_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class SurvivalObservation(BaseModel):
    """Observed discrete-time repayment / default outcome for an originated loan."""

    model_config = ConfigDict(frozen=True)

    application_id: str
    applicant_id: str
    application_ts: datetime
    tenor_months: int = Field(..., ge=1, le=24)
    event_observed: bool
    event_period: int = Field(..., ge=1, le=24)
    first_payment_default: bool = False
    lgd_realized: float = Field(default=0.0, ge=0.0, le=1.0)
    vintage_month: str = Field(..., pattern=r"^\d{4}-\d{2}$")

    @field_validator("application_ts")
    @classmethod
    def _normalize_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @model_validator(mode="after")
    def _check_period_bounds(self) -> SurvivalObservation:
        if self.event_period > self.tenor_months:
            raise ValueError("event_period cannot exceed tenor_months")
        expected_fpd = bool(self.event_observed and self.event_period == 1)
        if self.first_payment_default != expected_fpd:
            raise ValueError("first_payment_default must equal (event_observed and event_period == 1)")
        return self


class RuleHit(BaseModel):
    """Individual deterministic policy or fraud rule trigger."""

    model_config = ConfigDict(frozen=True)

    rule_code: str
    severity: str = Field(..., pattern=r"^(DECLINE|REVIEW|CAP)$")
    title_en: str
    title_fa: str
    description_en: str
    description_fa: str
    observed_value: float | int | str
    threshold_value: float | int | str


class HardRuleResult(BaseModel):
    """Aggregated result from the pre-ML deterministic rules engine."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    recommended_action: Optional[DecisionOutcome] = None
    hits: list[RuleHit] = Field(default_factory=list)
    max_allowed_cap_irr: Optional[int] = None


class SurvivalCurvePoint(BaseModel):
    """Monthly hazard, survival, and cumulative PD along the repayment horizon."""

    model_config = ConfigDict(frozen=True)

    period: int = Field(..., ge=1)
    hazard: float = Field(..., ge=0.0, le=1.0)
    survival_prob: float = Field(..., ge=0.0, le=1.0)
    cumulative_pd: float = Field(..., ge=0.0, le=1.0)


class ReasonCode(BaseModel):
    """Bilingual (Persian & English) TreeSHAP-grounded credit decision reason code."""

    model_config = ConfigDict(frozen=True)

    code: str
    feature: str
    shap_impact: float
    direction: str = Field(..., pattern=r"^(RISK_INCREASING|RISK_MITIGATING)$")
    feature_value: float
    title_en: str
    title_fa: str
    explanation_en: str
    explanation_fa: str


class LimitRecommendation(BaseModel):
    """Risk-adjusted profit-maximizing credit limit & installment sizing."""

    model_config = ConfigDict(frozen=True)

    recommended_limit_irr: int = Field(..., ge=0)
    recommended_tenor_months: int = Field(..., ge=1)
    monthly_installment_irr: int = Field(..., ge=0)
    expected_profit_irr: float
    expected_loss_irr: float
    naive_full_ticket_el_irr: float
    expected_loss_reduction_irr: float
    pd_at_recommended_tenor: float = Field(..., ge=0.0, le=1.0)
    pro_forma_dstir: float = Field(..., ge=0.0)


class UnderwriteRequest(BaseModel):
    """API payload for real-time underwriting."""

    model_config = ConfigDict(frozen=True)

    application: LoanApplication
    transactions: list[LedgerTransaction] = Field(default_factory=list)
    macro_preset: str = Field(default="baseline")
    include_shap: bool = Field(default=True)


class UnderwriteResponse(BaseModel):
    """Low-latency underwriting decision response with audit metadata."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    application_id: str
    applicant_id: str
    pit_cutoff_ts: datetime
    decision: DecisionOutcome
    pd_requested_tenor: float = Field(..., ge=0.0, le=1.0)
    pd_12m: float = Field(..., ge=0.0, le=1.0)
    survival_curve: list[SurvivalCurvePoint]
    limit_recommendation: LimitRecommendation
    hard_rule_result: HardRuleResult
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    pit_features: dict[str, float]
    model_version: str
    macro_preset: str
    inference_latency_ms: float = Field(..., ge=0.0)


class AuditLogRecord(BaseModel):
    """Structured audit log entry persisted for compliance and model monitoring."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    timestamp_utc: datetime
    application_id: str
    applicant_id: str
    pit_cutoff_ts: datetime
    decision: DecisionOutcome
    pd_requested_tenor: float
    recommended_limit_irr: int
    recommended_tenor_months: int
    hard_rule_codes: list[str]
    top_reason_codes: list[str]
    macro_preset: str
    model_version: str
    inference_latency_ms: float
    tx_count_total_input: int
    tx_count_pit_used: int


class HealthResponse(BaseModel):
    """Health and model readiness status payload."""

    model_config = ConfigDict(frozen=True)

    status: str
    model_ready: bool
    model_version: str
    calibration_brier: Optional[float] = None
    validation_auc: Optional[float] = None
    validation_ks: Optional[float] = None
    feature_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
