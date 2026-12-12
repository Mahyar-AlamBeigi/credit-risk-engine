"""Deterministic Hard-Rules Engine for Iranian BNPL policy & fraud screening.

Evaluated strictly on Point-in-Time cashflow features prior to ML survival scoring,
providing transparent, auditable bilingual (Persian & English) policy outcomes.
"""

from __future__ import annotations

from typing import Mapping

from src.config import DEFAULT_CONFIG, EngineConfig
from src.schemas import DecisionOutcome, HardRuleResult, LoanApplication, RuleHit


class HardRulesEngine:
    """Evaluates deterministic credit policy and circular-flow fraud rules."""

    def __init__(self, config: EngineConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config.hard_rules

    def evaluate(
        self,
        application: LoanApplication,
        pit_features: Mapping[str, float],
    ) -> HardRuleResult:
        """Run all deterministic policy & fraud filters on PIT features."""
        hits: list[RuleHit] = []

        obs_days = float(pit_features.get("observed_history_days", 0.0))
        tx_count_90d = float(pit_features.get("tx_count_90d", 0.0))
        nsf_30d = float(pit_features.get("nsf_bounce_count_30d", 0.0))
        nsf_90d = float(pit_features.get("nsf_bounce_count_90d", 0.0))
        circ_ratio = float(pit_features.get("circular_flow_ratio_30d", 0.0))
        circ_count = float(pit_features.get("rapid_p2p_roundtrip_count_30d", 0.0))
        bnpl_cps = float(pit_features.get("bnpl_counterparty_count_30d", 0.0))
        bnpl_disb_14d = float(pit_features.get("bnpl_recent_disbursements_14d", 0.0))
        dstir = float(pit_features.get("pro_forma_dstir", 0.0))
        inc_ratio = float(pit_features.get("declared_vs_observed_income_ratio", 1.0))

        # 1. Minimum observed bank ledger history & activity
        if obs_days < self.cfg.min_observed_history_days or tx_count_90d < self.cfg.min_tx_count_90d:
            hits.append(
                RuleHit(
                    rule_code="RULE_MIN_ACCOUNT_TENURE",
                    severity="DECLINE",
                    title_en="Insufficient Verified Ledger History",
                    title_fa="سابقه تراکنش بانکی ناکافی",
                    description_en=(
                        f"Observed PIT history is {obs_days:.1f} days ({int(tx_count_90d)} tx in 90d), "
                        f"below minimum policy ({self.cfg.min_observed_history_days}d / {self.cfg.min_tx_count_90d} tx)."
                    ),
                    description_fa=(
                        f"طول سابقه تراکنش تاییدشده {obs_days:.0f} روز ({int(tx_count_90d)} تراکنش در ۹۰ روز) "
                        f"و کمتر از حداقل مقررات ({self.cfg.min_observed_history_days} روز و {self.cfg.min_tx_count_90d} تراکنش) است."
                    ),
                    observed_value=round(obs_days, 1),
                    threshold_value=self.cfg.min_observed_history_days,
                )
            )

        # 2. Recent NSF / Bounced Cheque / Direct-Debit Failure
        if nsf_30d >= self.cfg.max_nsf_30d_decline or nsf_90d >= self.cfg.max_nsf_90d_decline:
            hits.append(
                RuleHit(
                    rule_code="RULE_RECENT_NSF_BOUNCE",
                    severity="DECLINE",
                    title_en="Frequent Insufficient-Funds / Bounced Debits",
                    title_fa="تکرار برگشت تراکنش / کسری موجودی",
                    description_en=(
                        f"Detected {int(nsf_30d)} NSF events in 30d and {int(nsf_90d)} in 90d "
                        f"(policy max {self.cfg.max_nsf_30d_decline - 1} in 30d / {self.cfg.max_nsf_90d_decline - 1} in 90d)."
                    ),
                    description_fa=(
                        f"تعداد {int(nsf_30d)} مورد عدم موجودی در ۳۰ روز اخیر و {int(nsf_90d)} مورد در ۹۰ روز اخیر "
                        f"مشاهده شد که از سقف مجاز سیاست اعتباری فراتر است."
                    ),
                    observed_value=int(max(nsf_30d, nsf_90d)),
                    threshold_value=self.cfg.max_nsf_30d_decline,
                )
            )

        # 3. Circular P2P Wash-Trading Detection
        if (
            circ_ratio >= self.cfg.max_circular_flow_ratio_30d
            and circ_count >= self.cfg.min_circular_roundtrips_decline
        ):
            hits.append(
                RuleHit(
                    rule_code="RULE_WASH_TRADING_CIRCULAR",
                    severity="DECLINE",
                    title_en="Circular P2P Turnover Inflation Detected",
                    title_fa="الگوی گردش حساب صوری و چرخشی",
                    description_en=(
                        f"{circ_ratio * 100:.1f}% of 30d P2P inflows matched rapid roundtrip outflows "
                        f"({int(circ_count)} loops within 24h), exceeding fraud filter ({self.cfg.max_circular_flow_ratio_30d * 100:.0f}%)."
                    ),
                    description_fa=(
                        f"{circ_ratio * 100:.1f}٪ از ورودی‌های کارت‌به‌کارت ۳۰ روز اخیر در کمتر از ۲۴ ساعت با مبلغ مشابه "
                        f"خارج شده است ({int(circ_count)} چرخه مشکوک به گردش‌سازی مصنوعی)."
                    ),
                    observed_value=round(circ_ratio, 3),
                    threshold_value=self.cfg.max_circular_flow_ratio_30d,
                )
            )

        # 4. Concurrent BNPL Loan Stacking Velocity
        if (
            bnpl_cps >= self.cfg.max_bnpl_counterparties_30d_decline
            or bnpl_disb_14d >= self.cfg.max_bnpl_disbursements_14d_decline
        ):
            hits.append(
                RuleHit(
                    rule_code="RULE_LOAN_STACKING_VELOCITY",
                    severity="DECLINE",
                    title_en="Excessive Concurrent BNPL Loan Stacking",
                    title_fa="انباشت همزمان تسهیلات و اقساط BNPL",
                    description_en=(
                        f"Active across {int(bnpl_cps)} BNPL/loan counterparties in 30d with "
                        f"{int(bnpl_disb_14d)} new disbursements in the last 14d."
                    ),
                    description_fa=(
                        f"تراکنش فعال با {int(bnpl_cps)} ارائه‌دهنده اعتبار در ۳۰ روز گذشته و دریافت "
                        f"{int(bnpl_disb_14d)} تسهیلات جدید در ۱۴ روز اخیر (ریسک انباشت بدهی)."
                    ),
                    observed_value=int(max(bnpl_cps, bnpl_disb_14d)),
                    threshold_value=self.cfg.max_bnpl_counterparties_30d_decline,
                )
            )

        # 5. Extreme Pro-Forma Debt-Service-to-Income Ratio
        if dstir > self.cfg.max_pro_forma_dstir_decline:
            hits.append(
                RuleHit(
                    rule_code="RULE_EXTREME_PRO_FORMA_DSTIR",
                    severity="DECLINE",
                    title_en="Unsustainable Pro-Forma Debt Service Ratio",
                    title_fa="نسبت بیش از حد مجاز اقساط به درآمد (DSTIR)",
                    description_en=(
                        f"Pro-forma DSTIR ({dstir * 100:.1f}%) exceeds hard policy ceiling "
                        f"({self.cfg.max_pro_forma_dstir_decline * 100:.0f}%)."
                    ),
                    description_fa=(
                        f"نسبت مجموع اقساط فعلی و قسط درخواستی به درآمد واقعی ({dstir * 100:.1f}٪) "
                        f"از سقف مجاز سیاست ({self.cfg.max_pro_forma_dstir_decline * 100:.0f}٪) بیشتر است."
                    ),
                    observed_value=round(dstir, 3),
                    threshold_value=self.cfg.max_pro_forma_dstir_decline,
                )
            )

        # 6. Severe Declared vs Observed Income Exaggeration -> Manual Review
        if (
            obs_days >= self.cfg.min_history_for_income_check_days
            and inc_ratio > self.cfg.max_declared_to_observed_income_review
        ):
            hits.append(
                RuleHit(
                    rule_code="RULE_INCOME_EXAGGERATION",
                    severity="REVIEW",
                    title_en="Declared Income Significantly Exceeds Verified Inflows",
                    title_fa="عدم تطابق شدید درآمد اظهاری با گردش حساب واقعی",
                    description_en=(
                        f"Declared monthly income is {inc_ratio:.2f}x observed net monthly inflows "
                        f"(review trigger > {self.cfg.max_declared_to_observed_income_review:.1f}x)."
                    ),
                    description_fa=(
                        f"درآمد اظهاری {inc_ratio:.1f} برابر میانگین واریزی واقعی حساب است و "
                        f"نیازمند بررسی مدارک شغلی و فیش حقوقی دارد."
                    ),
                    observed_value=round(inc_ratio, 2),
                    threshold_value=self.cfg.max_declared_to_observed_income_review,
                )
            )

        # 7. Single-Ticket Exposure Cap
        max_cap: int | None = None
        if application.requested_amount_irr > self.cfg.max_single_ticket_irr:
            max_cap = self.cfg.max_single_ticket_irr
            hits.append(
                RuleHit(
                    rule_code="RULE_MAX_TICKET_CAP",
                    severity="CAP",
                    title_en="Requested Amount Exceeds Retail BNPL Ticket Ceiling",
                    title_fa="تجاوز مبلغ درخواستی از سقف اعتباری محصول",
                    description_en=(
                        f"Requested {application.requested_amount_irr:,} IRR exceeds max retail ticket "
                        f"{self.cfg.max_single_ticket_irr:,} IRR; capping eligible exposure."
                    ),
                    description_fa=(
                        f"مبلغ درخواستی ({application.requested_amount_irr:,} ریال) بیش از سقف مجاز اعتبار خرد "
                        f"({self.cfg.max_single_ticket_irr:,} ریال) است و به سقف مجاز محدود می‌شود."
                    ),
                    observed_value=application.requested_amount_irr,
                    threshold_value=self.cfg.max_single_ticket_irr,
                )
            )

        has_decline = any(h.severity == "DECLINE" for h in hits)
        has_review = any(h.severity == "REVIEW" for h in hits)

        if has_decline:
            return HardRuleResult(
                passed=False,
                recommended_action=DecisionOutcome.DECLINE_HARD_RULE,
                hits=hits,
                max_allowed_cap_irr=0,
            )
        if has_review:
            return HardRuleResult(
                passed=False,
                recommended_action=DecisionOutcome.MANUAL_REVIEW,
                hits=hits,
                max_allowed_cap_irr=max_cap,
            )
        if max_cap is not None:
            return HardRuleResult(
                passed=True,
                recommended_action=DecisionOutcome.APPROVE_WITH_CAP,
                hits=hits,
                max_allowed_cap_irr=max_cap,
            )
        return HardRuleResult(passed=True, recommended_action=None, hits=[], max_allowed_cap_irr=None)
