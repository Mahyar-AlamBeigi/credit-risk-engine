"""TreeSHAP extractor mapped to Persian & English BNPL credit reason codes.

Uses `shap.TreeExplainer` over the monotonic LightGBM survival booster in log-odds
space, averaging per-period attributions across the requested tenor horizon and
translating top feature contributions into regulatory-grade bilingual reason codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import shap

from src.config import DEFAULT_CONFIG, EngineConfig
from src.models.survival_model import DiscreteSurvivalModel
from src.schemas import ReasonCode


@dataclass(frozen=True)
class _ReasonTemplate:
    code: str
    title_en: str
    title_fa: str
    desc_risk_en: str
    desc_risk_fa: str
    desc_mit_en: str
    desc_mit_fa: str


_REASON_CATALOG: dict[str, _ReasonTemplate] = {
    "pro_forma_dstir": _ReasonTemplate(
        code="RC_DSTIR",
        title_en="Pro-Forma Debt-Service-to-Income Ratio",
        title_fa="نسبت کل اقساط به درآمد (DSTIR)",
        desc_risk_en="Combined debt obligations consume {val:.1%} of verified monthly inflows.",
        desc_risk_fa="مجموع اقساط فعلی و درخواستی {val:.1%} از درآمد ماهانه تاییدشده را اشغال می‌کند.",
        desc_mit_en="Debt-service burden remains manageable at {val:.1%} of monthly income.",
        desc_mit_fa="بار بدهی ماهانه در سطح مطلوب ({val:.1%} درآمد) قرار دارد.",
    ),
    "liquidity_buffer_days": _ReasonTemplate(
        code="RC_LIQUIDITY_BUFFER",
        title_en="Cash Liquidity Buffer (Days of Spend)",
        title_fa="حاشیه نقدینگی حساب (روزهای پوشش هزینه)",
        desc_risk_en="Average 30d balance covers only {val:.1f} days of normal outflows.",
        desc_risk_fa="میانگین موجودی ۳۰ روزه تنها {val:.1f} روز از هزینه‌های عادی حساب را پوشش می‌دهد.",
        desc_mit_en="Strong 30d cash reserve covering {val:.1f} days of spending.",
        desc_mit_fa="ذخیره نقدینگی مناسب معادل {val:.1f} روز هزینه جاری در حساب وجود دارد.",
    ),
    "payday_48h_drain_ratio": _ReasonTemplate(
        code="RC_PAYDAY_DRAIN",
        title_en="Post-Payday Balance Depletion Speed",
        title_fa="سرعت تخلیه حساب پس از واریز حقوق",
        desc_risk_en="{val:.1%} of salary credits are withdrawn or transferred within 48 hours.",
        desc_risk_fa="{val:.1%} از حقوق واریزی ظرف ۴۸ ساعت اول از حساب خارج می‌شود.",
        desc_mit_en="Healthy post-salary balance retention ({val:.1%} drained in 48h).",
        desc_mit_fa="نگهداری مناسب موجودی پس از واریز حقوق (تخلیه {val:.1%} در ۴۸ ساعت).",
    ),
    "circular_flow_ratio_30d": _ReasonTemplate(
        code="RC_CIRCULAR_FLOW",
        title_en="Circular P2P Turnover Pattern",
        title_fa="الگوی تراکنش چرخشی کارت‌به‌کارت",
        desc_risk_en="{val:.1%} of 30d P2P inflows returned outward rapidly with matching amounts.",
        desc_risk_fa="{val:.1%} از واریزهای کارت‌به‌کارت ۳۰ روزه با مبلغ مشابه در کوتاه‌مدت بازگشت داده شده است.",
        desc_mit_en="Organic P2P transaction flow with minimal roundtrip activity ({val:.1%}).",
        desc_mit_fa="گردش مالی طبیعی بدون الگوی تراکنش چرخشی ({val:.1%}).",
    ),
    "nsf_bounce_count_90d": _ReasonTemplate(
        code="RC_NSF_HISTORY",
        title_en="Insufficient-Funds / Bounced Debit Events",
        title_fa="سابقه برگشت تراکنش و کسری موجودی",
        desc_risk_en="{val:.0f} bounced/insufficient-funds events recorded in the last 90 days.",
        desc_risk_fa="تعداد {val:.0f} مورد کسری موجودی یا برگشت برداشت در ۹۰ روز اخیر ثبت شده است.",
        desc_mit_en="Zero recent insufficient-funds or bounced debit incidents.",
        desc_mit_fa="عدم ثبت سابقه کسری موجودی یا برگشت تراکنش در ۹۰ روز اخیر.",
    ),
    "nsf_bounce_count_30d": _ReasonTemplate(
        code="RC_NSF_RECENT",
        title_en="Recent 30-Day NSF Incidents",
        title_fa="کسری موجودی ۳۰ روز اخیر",
        desc_risk_en="{val:.0f} insufficient-funds incidents in the past 30 days.",
        desc_risk_fa="{val:.0f} مورد کسری موجودی در ۳۰ روز گذشته رخ داده است.",
        desc_mit_en="Clean 30-day payment clearing record.",
        desc_mit_fa="سابقه پاک تسویه تراکنش‌ها در ۳۰ روز اخیر.",
    ),
    "bnpl_counterparty_count_30d": _ReasonTemplate(
        code="RC_LOAN_STACKING",
        title_en="Concurrent BNPL & Loan Counterparties",
        title_fa="تعدد پلتفرم‌های فعال BNPL و وام",
        desc_risk_en="Active obligations across {val:.0f} distinct BNPL/lending providers in 30 days.",
        desc_risk_fa="تراکنش فعال با {val:.0f} ارائه‌دهنده مختلف اعتبار خرد/وام در ۳۰ روز گذشته.",
        desc_mit_en="Low external BNPL stacking exposure ({val:.0f} active lenders).",
        desc_mit_fa="تعدد محدود اعتباردهندگان بیرونی ({val:.0f} نهاد).",
    ),
    "bnpl_recent_disbursements_14d": _ReasonTemplate(
        code="RC_RECENT_DISBURSEMENTS",
        title_en="Recent 14-Day Loan Origination Velocity",
        title_fa="شتاب دریافت تسهیلات جدید در ۱۴ روز اخیر",
        desc_risk_en="{val:.0f} new loan/BNPL disbursements detected within the past 14 days.",
        desc_risk_fa="{val:.0f} فقره واریز تسهیلات جدید طی ۱۴ روز گذشته شناسایی شده است.",
        desc_mit_en="No abnormal surge in recent short-term loan take-ups.",
        desc_mit_fa="عدم دریافت تسهیلات متعدد در بازه ۱۴ روزه اخیر.",
    ),
    "net_cashflow_margin_90d": _ReasonTemplate(
        code="RC_CASHFLOW_MARGIN",
        title_en="90-Day Net Cashflow Margin",
        title_fa="حاشیه جریان نقدی خالص ۹۰ روزه",
        desc_risk_en="Weak or negative 90d net savings margin ({val:.1%}).",
        desc_risk_fa="حاشیه پس‌انداز خالص ۹۰ روزه پایین یا منفی ({val:.1%}) است.",
        desc_mit_en="Positive 90-day net cashflow surplus ({val:.1%}).",
        desc_mit_fa="مازاد جریان نقدی خالص مثبت در ۹۰ روز گذشته ({val:.1%}).",
    ),
    "salary_regularity_score": _ReasonTemplate(
        code="RC_SALARY_STABILITY",
        title_en="Verified Payroll Deposit Consistency",
        title_fa="پایداری واریز منظم حقوق و دستمزد",
        desc_risk_en="Irregular or unverified monthly payroll inflows (score {val:.2f}/1.00).",
        desc_risk_fa="عدم مشاهده واریز منظم حقوق ماهانه (شاخص ثبات {val:.2f} از ۱).",
        desc_mit_en="Consistent verified payroll deposits across recent cycles ({val:.2f}/1.00).",
        desc_mit_fa="واریز منظم و پایدار حقوق در دوره‌های اخیر (شاخص {val:.2f} از ۱).",
    ),
    "income_volatility_cv": _ReasonTemplate(
        code="RC_INCOME_VOLATILITY",
        title_en="Monthly Inflow Volatility (CV)",
        title_fa="نوسان درآمد ماهانه",
        desc_risk_en="High month-to-month inflow variability (CV = {val:.2f}).",
        desc_risk_fa="نوسان بالای واریزی‌های ماهانه حساب (ضریب تغییرات {val:.2f}).",
        desc_mit_en="Stable month-to-month cash inflows (CV = {val:.2f}).",
        desc_mit_fa="ثبات مناسب ورودی‌های ماهانه حساب (ضریب تغییرات {val:.2f}).",
    ),
    "declared_vs_observed_income_ratio": _ReasonTemplate(
        code="RC_INCOME_VERIFICATION",
        title_en="Declared vs. Observed Income Alignment",
        title_fa="انطباق درآمد اظهاری با واریزی واقعی",
        desc_risk_en="Declared income is {val:.2f}x observed monthly inflows.",
        desc_risk_fa="درآمد اظهاری {val:.2f} برابر واریزی ماهانه مشاهده‌شده در حساب است.",
        desc_mit_en="Declared income aligns closely with verified bank inflows ({val:.2f}x).",
        desc_mit_fa="تطابق مناسب درآمد اظهاری با گردش ورودی واقعی ({val:.2f} برابر).",
    ),
    "zero_balance_tx_share_30d": _ReasonTemplate(
        code="RC_LOW_BALANCE_FREQ",
        title_en="Near-Zero Balance Frequency",
        title_fa="تکرار موجودی نزدیک به صفر",
        desc_risk_en="{val:.1%} of 30d transactions ended near zero balance.",
        desc_risk_fa="{val:.1%} از تراکنش‌های ۳۰ روز اخیر با موجودی بسیار پایین پایان یافته است.",
        desc_mit_en="Account maintains healthy balances across transactions ({val:.1%} near-zero).",
        desc_mit_fa="حفظ سطح موجودی مناسب در اغلب تراکنش‌ها ({val:.1%} نزدیک صفر).",
    ),
    "inflow_spike_ratio_7d_vs_90d": _ReasonTemplate(
        code="RC_WINDOW_DRESSING",
        title_en="Pre-Application 7-Day Inflow Spike",
        title_fa="جهش غیرعادی واریزی ۷ روز پیش از درخواست",
        desc_risk_en="7-day inflow velocity is {val:.2f}x the 90-day daily average.",
        desc_risk_fa="نرخ ورودی ۷ روز اخیر {val:.2f} برابر میانگین روزانه ۹۰ روز گذشته است.",
        desc_mit_en="Recent 7-day inflows align with historical baseline ({val:.2f}x).",
        desc_mit_fa="نرخ ورودی ۷ روز اخیر متناسب با روند ۹۰ روزه حساب است ({val:.2f} برابر).",
    ),
}


def _default_template(feature: str) -> _ReasonTemplate:
    clean_name = feature.replace("_", " ").title()
    return _ReasonTemplate(
        code=f"RC_{feature.upper()}",
        title_en=clean_name,
        title_fa=f"شاخص {clean_name}",
        desc_risk_en=f"{clean_name} value ({{val:.2f}}) increased modeled default hazard.",
        desc_risk_fa=f"مقدار شاخص {clean_name} ({{val:.2f}}) ریسک نکول را افزایش داده است.",
        desc_mit_en=f"{clean_name} value ({{val:.2f}}) reduced modeled default hazard.",
        desc_mit_fa=f"مقدار شاخص {clean_name} ({{val:.2f}}) ریسک نکول را کاهش داده است.",
    )


class BilingualReasonCodeExplainer:
    """Fast TreeSHAP attribution engine mapped to Persian & English reason codes."""

    def __init__(
        self,
        model: DiscreteSurvivalModel,
        config: EngineConfig = DEFAULT_CONFIG,
    ) -> None:
        if model.lgbm_model is None:
            raise RuntimeError("Survival model must be fitted before initializing TreeExplainer.")
        self.model = model
        self.config = config
        self.explainer = shap.TreeExplainer(model.lgbm_model.booster_, model_output="raw")

    def explain(
        self,
        pit_features: Mapping[str, float],
        horizon_months: int,
        top_k: int | None = None,
    ) -> list[ReasonCode]:
        """Compute TreeSHAP impacts averaged over `1..horizon_months` and map to reason codes."""
        k = top_k if top_k is not None else self.config.api.top_reason_codes
        horizon = max(1, min(int(horizon_months), self.config.model.max_horizon_months))
        X_mat = self.model.build_feature_matrix_for_periods(pit_features, max_horizon=horizon)

        shap_vals = self.explainer.shap_values(X_mat)
        if isinstance(shap_vals, list):
            # Binary classifiers in older/some SHAP paths return [neg_class, pos_class]
            shap_arr = np.asarray(shap_vals[-1], dtype=np.float64)
        else:
            shap_arr = np.asarray(shap_vals, dtype=np.float64)
            if shap_arr.ndim == 3:
                shap_arr = shap_arr[:, :, -1]

        mean_shap = np.mean(shap_arr, axis=0)
        feature_cols = self.model.feature_columns

        # Exclude `period_t` so reason codes focus on actionable applicant risk drivers
        candidates: list[tuple[str, float, float]] = []
        for idx, feat in enumerate(feature_cols):
            if feat == "period_t":
                continue
            impact = float(mean_shap[idx])
            val = float(pit_features.get(feat, 0.0))
            candidates.append((feat, impact, val))

        candidates.sort(key=lambda item: abs(item[1]), reverse=True)
        selected = candidates[:k]

        reason_codes: list[ReasonCode] = []
        for feat, impact, val in selected:
            tpl = _REASON_CATALOG.get(feat) or _default_template(feat)
            is_risk = impact >= 0.0
            direction = "RISK_INCREASING" if is_risk else "RISK_MITIGATING"
            desc_en = (tpl.desc_risk_en if is_risk else tpl.desc_mit_en).format(val=val)
            desc_fa = (tpl.desc_risk_fa if is_risk else tpl.desc_mit_fa).format(val=val)
            reason_codes.append(
                ReasonCode(
                    code=tpl.code,
                    feature=feat,
                    shap_impact=round(impact, 5),
                    direction=direction,
                    feature_value=round(val, 4),
                    title_en=tpl.title_en,
                    title_fa=tpl.title_fa,
                    explanation_en=desc_en,
                    explanation_fa=desc_fa,
                )
            )
        return reason_codes
