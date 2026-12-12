"""Expected-profit dynamic credit limit & installment tenor optimizer.

Vectorized candidate evaluation over `(limit_irr, tenor_months)` pairs using
the monotonic discrete-time survival curve to maximize risk-adjusted net profit
while bounding Pro-Forma DSTIR and tenor cumulative PD.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from src.config import DEFAULT_CONFIG, EngineConfig, MACRO_PRESETS, MacroShockPreset
from src.models.survival_model import DiscreteSurvivalModel
from src.schemas import HardRuleResult, LimitRecommendation, LoanApplication


class LimitOptimizer:
    """Computes risk-adjusted profit-maximizing BNPL credit limits and tenors."""

    def __init__(
        self,
        model: DiscreteSurvivalModel,
        config: EngineConfig = DEFAULT_CONFIG,
    ) -> None:
        self.model = model
        self.config = config
        self.econ = config.economics
        self.feat_cfg = config.features

    def _compute_installment(self, principal_irr: float, tenor_months: int) -> float:
        return principal_irr * (1.0 + self.econ.monthly_financing_markup_rate * tenor_months) / max(1, tenor_months)

    def _compute_observed_monthly_income_irr(self, pit_features: Mapping[str, float]) -> float:
        inflow_90_irr = float(pit_features.get("inflow_90d_m_irr", 0.0)) * 1_000_000.0
        circ_ratio = float(pit_features.get("circular_flow_ratio_30d", 0.0))
        # Conservative net income denominator
        est_monthly = (inflow_90_irr * (1.0 - 0.5 * circ_ratio)) / 3.0
        return max(est_monthly, self.feat_cfg.income_floor_irr)

    def _evaluate_candidates_batch(
        self,
        base_features: Mapping[str, float],
        candidates: list[tuple[int, int]],
        observed_monthly_income_irr: float,
        existing_debt_30d_irr: float,
        lgd_effective: float,
    ) -> list[dict[str, float]]:
        """Evaluate all `(limit_irr, tenor)` candidates in one vectorized LightGBM call."""
        if not candidates:
            return []

        feature_cols = self.model.feature_columns
        base_vec = np.array(
            [float(base_features.get(col, 0.0)) if col != "period_t" else 1.0 for col in feature_cols],
            dtype=np.float64,
        )

        idx_period = feature_cols.index("period_t")
        idx_req_amt = feature_cols.index("requested_amount_m_irr")
        idx_tenor = feature_cols.index("requested_tenor_months")
        idx_inst = feature_cols.index("proposed_monthly_installment_m_irr")
        idx_dstir = feature_cols.index("pro_forma_dstir")

        total_rows = sum(tenor for _, tenor in candidates)
        X_mat = np.empty((total_rows, len(feature_cols)), dtype=np.float64)

        slices: list[tuple[int, int, int, int, float, float]] = []
        cursor = 0
        for limit_irr, tenor in candidates:
            inst_irr = self._compute_installment(float(limit_irr), tenor)
            dstir = float(np.clip((existing_debt_30d_irr + inst_irr) / observed_monthly_income_irr, 0.0, 5.0))

            block = np.tile(base_vec, (tenor, 1))
            block[:, idx_period] = np.arange(1, tenor + 1, dtype=np.float64)
            block[:, idx_req_amt] = float(limit_irr) / 1_000_000.0
            block[:, idx_tenor] = float(tenor)
            block[:, idx_inst] = inst_irr / 1_000_000.0
            block[:, idx_dstir] = dstir

            X_mat[cursor : cursor + tenor, :] = block
            slices.append((cursor, cursor + tenor, limit_irr, tenor, inst_irr, dstir))
            cursor += tenor

        all_hazards = self.model.predict_hazard_matrix(X_mat)

        results: list[dict[str, float]] = []
        for start, end, limit_irr, tenor, inst_irr, dstir in slices:
            h_vec = all_hazards[start:end]
            surv = np.cumprod(1.0 - h_vec)
            surv_prev = np.concatenate(([1.0], surv[:-1]))
            default_prob_period = surv_prev - surv

            # Declining installment principal EAD schedule
            t_grid = np.arange(1, tenor + 1, dtype=np.float64)
            ead = float(limit_irr) * ((tenor - t_grid + 1.0) / float(tenor))

            el_irr = float(np.sum(default_prob_period * ead * lgd_effective))
            mdr_rev = float(limit_irr) * self.econ.merchant_mdr_rate
            markup_rev = float(limit_irr) * self.econ.monthly_financing_markup_rate * float(np.sum(surv))
            funding_cost = float(np.sum(surv_prev * ead * self.econ.monthly_cost_of_funds))
            servicing = float(self.econ.origination_servicing_cost_irr)

            expected_profit = (mdr_rev + markup_rev) - el_irr - funding_cost - servicing
            cum_pd = float(np.clip(1.0 - surv[-1], 0.0, 1.0))

            results.append({
                "limit_irr": float(limit_irr),
                "tenor": float(tenor),
                "installment_irr": inst_irr,
                "dstir": dstir,
                "cum_pd": cum_pd,
                "el_irr": el_irr,
                "expected_profit_irr": expected_profit,
            })
        return results

    def optimize(
        self,
        application: LoanApplication,
        pit_features: Mapping[str, float],
        hard_rule_result: Optional[HardRuleResult] = None,
        macro_preset_name: str = "baseline",
        macro_preset: Optional[MacroShockPreset] = None,
    ) -> LimitRecommendation:
        """Select optimal credit limit & tenor maximizing expected risk-adjusted profit."""
        macro: MacroShockPreset = (
            macro_preset
            if macro_preset is not None
            else MACRO_PRESETS.get(macro_preset_name, MACRO_PRESETS["baseline"])
        )
        lgd_eff = float(np.clip(self.econ.lgd_assumption * macro.lgd_uplift_multiplier, 0.1, 0.95))

        observed_monthly_income = self._compute_observed_monthly_income_irr(pit_features)
        existing_debt_30d = float(pit_features.get("existing_debt_service_30d_m_irr", 0.0)) * 1_000_000.0

        req_amt = int(application.requested_amount_irr)
        req_tenor = int(min(max(application.requested_tenor_months, 3), self.config.model.max_horizon_months))

        # Always compute naive full-ticket EL for loss-reduction benchmarking
        naive_eval = self._evaluate_candidates_batch(
            base_features=pit_features,
            candidates=[(req_amt, req_tenor)],
            observed_monthly_income_irr=observed_monthly_income,
            existing_debt_30d_irr=existing_debt_30d,
            lgd_effective=lgd_eff,
        )[0]
        naive_el = float(naive_eval["el_irr"])

        # Hard-rule declines receive zero limit immediately
        if hard_rule_result is not None and not hard_rule_result.passed:
            return LimitRecommendation(
                recommended_limit_irr=0,
                recommended_tenor_months=req_tenor,
                monthly_installment_irr=0,
                expected_profit_irr=0.0,
                expected_loss_irr=0.0,
                naive_full_ticket_el_irr=naive_el,
                expected_loss_reduction_irr=naive_el,
                pd_at_recommended_tenor=float(naive_eval["cum_pd"]),
                pro_forma_dstir=float(naive_eval["dstir"]),
            )

        policy_cap = min(
            self.econ.max_approved_limit_irr,
            req_amt,
            int(observed_monthly_income * self.econ.max_income_multiple),
        )
        if hard_rule_result is not None and hard_rule_result.max_allowed_cap_irr is not None:
            policy_cap = min(policy_cap, int(hard_rule_result.max_allowed_cap_irr))

        if policy_cap < self.econ.min_approved_limit_irr:
            return LimitRecommendation(
                recommended_limit_irr=0,
                recommended_tenor_months=req_tenor,
                monthly_installment_irr=0,
                expected_profit_irr=0.0,
                expected_loss_irr=0.0,
                naive_full_ticket_el_irr=naive_el,
                expected_loss_reduction_irr=naive_el,
                pd_at_recommended_tenor=float(naive_eval["cum_pd"]),
                pro_forma_dstir=float(naive_eval["dstir"]),
            )

        # Build deduplicated limit grid up to policy_cap
        step = max(self.econ.limit_step_irr, (policy_cap - self.econ.min_approved_limit_irr) // 12 or self.econ.limit_step_irr)
        limits_set = set(range(self.econ.min_approved_limit_irr, policy_cap + 1, step))
        limits_set.add(policy_cap)
        if self.econ.min_approved_limit_irr <= req_amt <= policy_cap:
            limits_set.add(req_amt)
        limit_grid = sorted(limits_set)

        tenors_set = set(self.econ.candidate_tenors)
        tenors_set.add(req_tenor)
        tenor_grid = sorted(t for t in tenors_set if 1 <= t <= self.config.model.max_horizon_months)

        candidates = [(lim, ten) for lim in limit_grid for ten in tenor_grid]
        evals = self._evaluate_candidates_batch(
            base_features=pit_features,
            candidates=candidates,
            observed_monthly_income_irr=observed_monthly_income,
            existing_debt_30d_irr=existing_debt_30d,
            lgd_effective=lgd_eff,
        )

        feasible = [
            ev
            for ev in evals
            if ev["cum_pd"] <= self.econ.max_acceptable_pd_tenor
            and ev["dstir"] <= self.econ.max_dstir_for_approval
            and ev["expected_profit_irr"] > 0.0
        ]

        if not feasible:
            return LimitRecommendation(
                recommended_limit_irr=0,
                recommended_tenor_months=req_tenor,
                monthly_installment_irr=0,
                expected_profit_irr=0.0,
                expected_loss_irr=0.0,
                naive_full_ticket_el_irr=naive_el,
                expected_loss_reduction_irr=naive_el,
                pd_at_recommended_tenor=float(naive_eval["cum_pd"]),
                pro_forma_dstir=float(naive_eval["dstir"]),
            )

        # Maximize expected profit; break near-ties toward requested tenor/amount
        best = max(
            feasible,
            key=lambda ev: (
                ev["expected_profit_irr"],
                -abs(ev["tenor"] - req_tenor),
                ev["limit_irr"],
            ),
        )
        chosen_el = float(best["el_irr"])
        return LimitRecommendation(
            recommended_limit_irr=int(best["limit_irr"]),
            recommended_tenor_months=int(best["tenor"]),
            monthly_installment_irr=int(round(best["installment_irr"])),
            expected_profit_irr=float(best["expected_profit_irr"]),
            expected_loss_irr=chosen_el,
            naive_full_ticket_el_irr=naive_el,
            expected_loss_reduction_irr=max(0.0, naive_el - chosen_el),
            pd_at_recommended_tenor=float(best["cum_pd"]),
            pro_forma_dstir=float(best["dstir"]),
        )
