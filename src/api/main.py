"""Low-latency FastAPI underwriting service (/v1/underwrite) with audit logging.

Maintains a strict <200ms inference SLA via preloaded LightGBM survival &
Isotonic calibration artifacts, vectorized dynamic limit grid optimization,
and C++-backed TreeSHAP bilingual reason code extraction.
"""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Optional
import uuid

from fastapi import FastAPI, HTTPException

from src.adapters.base_adapter import SyntheticIranAdapter
from src.config import (
    DEFAULT_AUDIT_LOG_PATH,
    DEFAULT_CONFIG,
    DEFAULT_MODEL_BUNDLE_PATH,
    EngineConfig,
    MACRO_PRESETS,
)
from src.explainability.reason_codes import BilingualReasonCodeExplainer
from src.features.pit_features import PITFeatureStore
from src.models.limit_optimizer import LimitOptimizer
from src.models.survival_model import DiscreteSurvivalModel
from src.monitoring.drift_vintage import apply_inflation_shock_to_feature_dict
from src.rules.hard_rules import HardRulesEngine
from src.schemas import (
    AuditLogRecord,
    DecisionOutcome,
    HealthResponse,
    UnderwriteRequest,
    UnderwriteResponse,
)


class UnderwritingEngine:
    """In-process underwriting orchestrator loaded once at API startup."""

    def __init__(
        self,
        model: DiscreteSurvivalModel,
        config: EngineConfig = DEFAULT_CONFIG,
        audit_log_path: Optional[Path] = DEFAULT_AUDIT_LOG_PATH,
    ) -> None:
        self.config = config
        self.model = model
        self.feature_store = PITFeatureStore(config=config)
        self.hard_rules = HardRulesEngine(config=config)
        self.limit_optimizer = LimitOptimizer(model=model, config=config)
        self.explainer = BilingualReasonCodeExplainer(model=model, config=config)
        self.audit_log_path = audit_log_path
        self.audit_buffer: deque[AuditLogRecord] = deque(
            maxlen=config.api.max_audit_history_in_memory
        )

    @classmethod
    def bootstrap_default(
        cls,
        bundle_path: Path = DEFAULT_MODEL_BUNDLE_PATH,
        audit_log_path: Optional[Path] = DEFAULT_AUDIT_LOG_PATH,
        config: EngineConfig = DEFAULT_CONFIG,
    ) -> UnderwritingEngine:
        """Load persisted model bundle or train on synthetic Iranian portfolio if absent."""
        if bundle_path.exists():
            model = DiscreteSurvivalModel.load(bundle_path)
        else:
            ds = SyntheticIranAdapter(config=config, n_applicants=600, seed=config.simulator.random_seed).load()
            feat_store = PITFeatureStore(config=config)
            feat_df = feat_store.compute_batch(ds.applications, ds.transactions)
            if ds.outcomes is None:
                raise RuntimeError("Synthetic adapter must produce survival outcomes")
            model = DiscreteSurvivalModel(config=config)
            model.fit(feat_df, ds.outcomes)
            model.save(bundle_path)
        return cls(model=model, config=config, audit_log_path=audit_log_path)

    def _record_audit(self, record: AuditLogRecord) -> None:
        self.audit_buffer.appendleft(record)
        if self.audit_log_path is not None:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(record.model_dump_json() + "\n")

    def underwrite(self, request: UnderwriteRequest) -> UnderwriteResponse:
        """Execute end-to-end PIT feature extraction, rules, survival scoring, and audit logging."""
        t0 = time.perf_counter()
        request_id = f"REQ_{uuid.uuid4().hex[:12].upper()}"

        if request.macro_preset not in MACRO_PRESETS:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown macro_preset '{request.macro_preset}'. Choose from {sorted(MACRO_PRESETS.keys())}.",
            )

        # 1. Zero-leakage Point-in-Time feature computation
        pit_features, pit_tx_used = self.feature_store.compute_single(
            application=request.application,
            transactions=request.transactions,
        )
        if request.macro_preset != "baseline":
            pit_features = apply_inflation_shock_to_feature_dict(
                pit_features,
                macro=MACRO_PRESETS[request.macro_preset],
                baseline_macro=MACRO_PRESETS["baseline"],
            )

        # 2. Pre-ML deterministic policy & wash-trading rules
        hard_rule_result = self.hard_rules.evaluate(
            application=request.application,
            pit_features=pit_features,
        )

        # 3. Monotonic discrete-time survival curve (1..12m)
        curve = self.model.predict_survival_curve(
            pit_features=pit_features,
            horizon_months=self.config.model.max_horizon_months,
        )
        req_tenor = min(max(request.application.requested_tenor_months, 1), len(curve))
        pd_requested = curve[req_tenor - 1].cumulative_pd
        pd_12m = curve[-1].cumulative_pd

        # 4. Expected-profit dynamic credit limit & tenor optimization
        limit_rec = self.limit_optimizer.optimize(
            application=request.application,
            pit_features=pit_features,
            hard_rule_result=hard_rule_result,
            macro_preset_name=request.macro_preset,
        )

        # 5. Final underwriting decision synthesis
        if not hard_rule_result.passed:
            assert hard_rule_result.recommended_action is not None
            decision = hard_rule_result.recommended_action
        elif limit_rec.recommended_limit_irr <= 0:
            decision = DecisionOutcome.DECLINE_RISK
        elif (
            limit_rec.recommended_limit_irr < request.application.requested_amount_irr
            or hard_rule_result.recommended_action == DecisionOutcome.APPROVE_WITH_CAP
        ):
            decision = DecisionOutcome.APPROVE_WITH_CAP
        else:
            decision = DecisionOutcome.APPROVE

        # 6. TreeSHAP bilingual Persian/English reason codes
        reason_codes = (
            self.explainer.explain(
                pit_features=pit_features,
                horizon_months=req_tenor,
                top_k=self.config.api.top_reason_codes,
            )
            if request.include_shap
            else []
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        # 7. Audit logging
        audit_rec = AuditLogRecord(
            request_id=request_id,
            timestamp_utc=datetime.now(timezone.utc),
            application_id=request.application.application_id,
            applicant_id=request.application.applicant_id,
            pit_cutoff_ts=request.application.application_ts,
            decision=decision,
            pd_requested_tenor=round(pd_requested, 6),
            recommended_limit_irr=limit_rec.recommended_limit_irr,
            recommended_tenor_months=limit_rec.recommended_tenor_months,
            hard_rule_codes=[h.rule_code for h in hard_rule_result.hits],
            top_reason_codes=[r.code for r in reason_codes],
            macro_preset=request.macro_preset,
            model_version=self.config.api.model_version,
            inference_latency_ms=round(latency_ms, 3),
            tx_count_total_input=len(request.transactions),
            tx_count_pit_used=pit_tx_used,
        )
        self._record_audit(audit_rec)

        return UnderwriteResponse(
            request_id=request_id,
            application_id=request.application.application_id,
            applicant_id=request.application.applicant_id,
            pit_cutoff_ts=request.application.application_ts,
            decision=decision,
            pd_requested_tenor=pd_requested,
            pd_12m=pd_12m,
            survival_curve=curve,
            limit_recommendation=limit_rec,
            hard_rule_result=hard_rule_result,
            reason_codes=reason_codes,
            pit_features=pit_features,
            model_version=self.config.api.model_version,
            macro_preset=request.macro_preset,
            inference_latency_ms=round(latency_ms, 3),
        )


def create_app(engine: Optional[UnderwritingEngine] = None) -> FastAPI:
    """Create FastAPI underwriting service with optional injected engine for testing."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if engine is not None:
            fastapi_app.state.engine = engine
        elif not hasattr(fastapi_app.state, "engine") or fastapi_app.state.engine is None:
            fastapi_app.state.engine = UnderwritingEngine.bootstrap_default()
        yield

    fastapi_app = FastAPI(
        title="Iranian BNPL Alternative Credit Risk Engine",
        version=DEFAULT_CONFIG.api.model_version,
        description=(
            "Low-latency zero-leakage underwriting API combining DuckDB/Polars PIT features, "
            "deterministic fraud/policy rules, monotonic LightGBM discrete survival calibration, "
            "dynamic limit optimization, and Persian/English TreeSHAP reason codes."
        ),
        lifespan=lifespan,
    )
    if engine is not None:
        fastapi_app.state.engine = engine

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        eng: Optional[UnderwritingEngine] = getattr(fastapi_app.state, "engine", None)
        if eng is None:
            return HealthResponse(
                status="initializing",
                model_ready=False,
                model_version=DEFAULT_CONFIG.api.model_version,
                feature_count=len(DEFAULT_CONFIG.model.feature_columns),
            )
        rep = eng.model.training_report
        return HealthResponse(
            status="ok",
            model_ready=True,
            model_version=eng.config.api.model_version,
            calibration_brier=rep.val_brier_calibrated if rep else None,
            validation_auc=rep.val_auc_loan_cumulative if rep else None,
            validation_ks=rep.val_ks_loan_cumulative if rep else None,
            feature_count=len(eng.model.feature_columns),
            metadata=rep.to_dict() if rep else {},
        )

    @fastapi_app.post("/v1/underwrite", response_model=UnderwriteResponse)
    def underwrite(request: UnderwriteRequest) -> UnderwriteResponse:
        eng: Optional[UnderwritingEngine] = getattr(fastapi_app.state, "engine", None)
        if eng is None:
            eng = UnderwritingEngine.bootstrap_default()
            fastapi_app.state.engine = eng
        return eng.underwrite(request)

    @fastapi_app.get("/v1/audit/recent", response_model=list[AuditLogRecord])
    def recent_audits(limit: int = 25) -> list[AuditLogRecord]:
        eng: Optional[UnderwritingEngine] = getattr(fastapi_app.state, "engine", None)
        if eng is None:
            return []
        bounded = max(1, min(limit, 200))
        return list(eng.audit_buffer)[:bounded]

    return fastapi_app


app = create_app()
