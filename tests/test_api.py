"""FastAPI endpoint (/health, /v1/underwrite, /v1/audit/recent) & SLA latency tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from src.adapters.base_adapter import SyntheticIranAdapter
from src.api.main import UnderwritingEngine, create_app
from src.features.pit_features import PITFeatureStore
from src.models.survival_model import DiscreteSurvivalModel
from src.schemas import (
    DecisionOutcome,
    LedgerTransaction,
    LoanApplication,
    TxCategory,
    TxChannel,
    TxDirection,
)


def _build_test_engine(tmp_path: Path) -> UnderwritingEngine:
    ds = SyntheticIranAdapter(n_applicants=250, seed=123).load()
    store = PITFeatureStore()
    feat_df = store.compute_batch(ds.applications, ds.transactions)
    assert ds.outcomes is not None
    model = DiscreteSurvivalModel()
    model.fit(feat_df, ds.outcomes)
    return UnderwritingEngine(model=model, audit_log_path=tmp_path / "audit.jsonl")


def _make_prime_ledger(applicant_id: str, app_ts: datetime) -> list[dict]:
    txs: list[dict] = []
    bal = 120_000_000
    seq = 0
    for m in (3, 2, 1):
        sal_ts = app_ts - timedelta(days=30 * m - 2)
        seq += 1
        bal += 320_000_000
        txs.append({
            "tx_id": f"{applicant_id}_TX_{seq:03d}",
            "applicant_id": applicant_id,
            "timestamp": sal_ts.isoformat(),
            "direction": "CREDIT",
            "amount_irr": 320_000_000,
            "balance_after_irr": bal,
            "category": "SALARY",
            "channel": "SATNA",
            "counterparty_id": "TECH_PAYROLL",
        })
        for d in (5, 12, 19):
            seq += 1
            bal -= 45_000_000
            txs.append({
                "tx_id": f"{applicant_id}_TX_{seq:03d}",
                "applicant_id": applicant_id,
                "timestamp": (sal_ts + timedelta(days=d)).isoformat(),
                "direction": "DEBIT",
                "amount_irr": 45_000_000,
                "balance_after_irr": bal,
                "category": "POS_ESSENTIAL",
                "channel": "SHAPARAK_POS",
                "counterparty_id": f"SHOP_{d}",
            })
    return txs


def test_api_underwrite_approval_latency_and_audit(tmp_path: Path) -> None:
    engine = _build_test_engine(tmp_path)
    app = create_app(engine=engine)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["model_ready"] is True
    assert health_data["status"] == "ok"

    app_ts = datetime(2025, 9, 15, 11, 0, 0, tzinfo=timezone.utc)
    ledger = _make_prime_ledger("API_PRIME_1", app_ts)
    payload = {
        "application": {
            "application_id": "API_APP_001",
            "applicant_id": "API_PRIME_1",
            "application_ts": app_ts.isoformat(),
            "requested_amount_irr": 120_000_000,
            "requested_tenor_months": 6,
            "declared_monthly_income_irr": 330_000_000,
            "merchant_category": "DIGITAL_RETAIL",
        },
        "transactions": ledger,
        "macro_preset": "baseline",
        "include_shap": True,
    }

    # Warm-up call + SLA check
    resp1 = client.post("/v1/underwrite", json=payload)
    assert resp1.status_code == 200
    resp2 = client.post("/v1/underwrite", json=payload)
    assert resp2.status_code == 200
    body = resp2.json()

    assert body["decision"] in (DecisionOutcome.APPROVE.value, DecisionOutcome.APPROVE_WITH_CAP.value)
    assert body["limit_recommendation"]["recommended_limit_irr"] > 0
    assert len(body["survival_curve"]) == 12
    assert len(body["reason_codes"]) == 4
    assert all(len(rc["title_fa"]) > 0 for rc in body["reason_codes"])
    assert body["inference_latency_ms"] < 200.0

    # Future leakage immunity via API: append massive post-app bounce and assert identical PD
    future_bounce = {
        "tx_id": "FUTURE_BOUNCE",
        "applicant_id": "API_PRIME_1",
        "timestamp": (app_ts + timedelta(seconds=5)).isoformat(),
        "direction": "DEBIT",
        "amount_irr": 50_000_000,
        "balance_after_irr": 100,
        "category": "NSF_OR_BOUNCE",
        "channel": "INTERNAL",
        "counterparty_id": "BNPL_FUTURE",
    }
    payload_future = dict(payload)
    payload_future["transactions"] = ledger + [future_bounce]
    resp3 = client.post("/v1/underwrite", json=payload_future)
    assert resp3.status_code == 200
    assert abs(resp3.json()["pd_requested_tenor"] - body["pd_requested_tenor"]) < 1e-12

    # Audit endpoint verification
    audit_resp = client.get("/v1/audit/recent")
    assert audit_resp.status_code == 200
    audits = audit_resp.json()
    assert len(audits) >= 3
    assert audits[0]["application_id"] == "API_APP_001"
    assert (tmp_path / "audit.jsonl").exists()


def test_api_hard_rule_wash_trade_decline_and_validation(tmp_path: Path) -> None:
    engine = _build_test_engine(tmp_path)
    app = create_app(engine=engine)
    client = TestClient(app)

    app_ts = datetime(2025, 9, 15, 11, 0, 0, tzinfo=timezone.utc)
    txs = _make_prime_ledger("API_WASH_1", app_ts)
    bal = txs[-1]["balance_after_irr"]
    # Add 3 circular wash-trade loops in the 10 days before application
    for k in range(3):
        in_ts = app_ts - timedelta(days=10 - k * 2)
        bal += 200_000_000
        txs.append({
            "tx_id": f"WASH_IN_{k}",
            "applicant_id": "API_WASH_1",
            "timestamp": in_ts.isoformat(),
            "direction": "CREDIT",
            "amount_irr": 200_000_000,
            "balance_after_irr": bal,
            "category": "P2P_IN",
            "channel": "CARD_TO_CARD",
            "counterparty_id": "MULE_01",
        })
        bal -= 198_000_000
        txs.append({
            "tx_id": f"WASH_OUT_{k}",
            "applicant_id": "API_WASH_1",
            "timestamp": (in_ts + timedelta(hours=3)).isoformat(),
            "direction": "DEBIT",
            "amount_irr": 198_000_000,
            "balance_after_irr": bal,
            "category": "P2P_OUT",
            "channel": "CARD_TO_CARD",
            "counterparty_id": "MULE_01",
        })

    resp = client.post(
        "/v1/underwrite",
        json={
            "application": {
                "application_id": "API_APP_WASH",
                "applicant_id": "API_WASH_1",
                "application_ts": app_ts.isoformat(),
                "requested_amount_irr": 200_000_000,
                "requested_tenor_months": 6,
                "declared_monthly_income_irr": 320_000_000,
            },
            "transactions": txs,
            "macro_preset": "baseline",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] == DecisionOutcome.DECLINE_HARD_RULE.value
    assert data["limit_recommendation"]["recommended_limit_irr"] == 0
    assert any(h["rule_code"] == "RULE_WASH_TRADING_CIRCULAR" for h in data["hard_rule_result"]["hits"])

    # Invalid negative requested_amount_irr -> 422 Pydantic validation error
    bad_resp = client.post(
        "/v1/underwrite",
        json={
            "application": {
                "application_id": "BAD",
                "applicant_id": "U_BAD",
                "application_ts": app_ts.isoformat(),
                "requested_amount_irr": -100,
                "requested_tenor_months": 6,
                "declared_monthly_income_irr": 100_000_000,
            },
            "transactions": [],
        },
    )
    assert bad_resp.status_code == 422
