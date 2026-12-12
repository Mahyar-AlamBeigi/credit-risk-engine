# `credit-risk-engine` — Iranian BNPL & Installment Alternative Credit Risk Engine

Production-grade modular MVP for alternative cashflow underwriting, discrete-time default survival modeling, dynamic limit sizing, and macroeconomic inflation stress-testing tailored to the Iranian BNPL & retail installment-lending ecosystem.

## Architecture Overview

```text
Raw Ledger / CSV / Public Benchmarks (src/adapters/base_adapter.py)
   │
   ▼
Zero-Leakage Point-in-Time Feature Store (src/features/pit_features.py — DuckDB + Polars ASOF)
   │
   ├──► Deterministic Hard-Rules & Fraud Filter (src/rules/hard_rules.py)
   │       └─ Min history, NSF/bounced debit, circular P2P wash-trading, loan stacking, DSTIR cap
   │
   ├──► Monotonic Discrete-Time Survival Model (src/models/survival_model.py)
   │       └─ Person-Period expansion + Monotonic LightGBM + Grouped OOF Isotonic Calibration
   │
   ├──► Expected-Profit Dynamic Limit Optimizer (src/models/limit_optimizer.py)
   │       └─ Vectorized (limit, tenor) grid search maximizing RAROC / Expected Net Margin
   │
   ├──► Bilingual TreeSHAP Explainability (src/explainability/reason_codes.py)
   │       └─ Log-odds TreeExplainer mapped to Persian (فارسی) & English reason codes
   │
   └──► FastAPI Inference Service (<200ms SLA) & Streamlit Stress-Test Dashboard
```

## Key Quantitative & Systems Guarantees

1. **Accounting-Consistent Ledger Simulator ([iran_cashflow_sim.py](file:///c:/Users/Lenovo/Desktop/credit-scoring/src/simulator/iran_cashflow_sim.py)):** Generates transactions in integer IRR (`1 Toman = 10 IRR`) enforcing strict running-balance conservation (`balance_after[i] == balance_after[i-1] + signed_amount[i]`), non-negative deposit balances with realistic NSF bounces, circular P2P wash-trading loops, loan stacking, and post-application future transactions to stress-test leakage immunity.
2. **Zero-Leakage Point-in-Time Feature Store ([pit_features.py](file:///c:/Users/Lenovo/Desktop/credit-scoring/src/features/pit_features.py)):** Combines Polars `join_asof` and DuckDB temporal SQL filtering (`tx.timestamp <= app.application_ts`) using the identical execution path for offline training and online serving.
3. **Monotonic Survival & Calibration ([survival_model.py](file:///c:/Users/Lenovo/Desktop/credit-scoring/src/models/survival_model.py)):** Converts censored repayment trajectories into person-period rows, trains monotonically constrained LightGBM hazards, and calibrates out-of-fold predictions with `IsotonicRegression`.
4. **Macro Inflation & Wage-Lag Stress Testing ([drift_vintage.py](file:///c:/Users/Lenovo/Desktop/credit-scoring/src/monitoring/drift_vintage.py)):** Simulates Iranian CPI spikes with lagged nominal wage indexation, computes Population Stability Index (PSI) drift, Kaplan-Meier vintage curves, and quantifies Expected Loss reduction from dynamic limits vs. naive static approvals.

## Quickstart

### 1. Install Dependencies
```bash
pip install -e ".[dev]"
```

### 2. Run the Test Suite (Invariants, Anti-Leakage, Monotonicity, API SLA)
```bash
pytest
```

### 3. Start the Low-Latency FastAPI Underwriting Service
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
- Health check: `GET http://localhost:8000/health`
- Underwriting endpoint: `POST http://localhost:8000/v1/underwrite`
- Recent audit logs: `GET http://localhost:8000/v1/audit/recent`

### 4. Launch the Interactive Investor & Stress-Test Dashboard
```bash
streamlit run src/dashboard/app.py
```
