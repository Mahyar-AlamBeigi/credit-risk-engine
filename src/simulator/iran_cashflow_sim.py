"""Accounting-consistent Iranian bank ledger and discrete-time survival simulator.

Generates realistic retail BNPL & installment applicants across multiple behavioral
segments (salaried prime, gig volatile, loan stackers, thin buffer, wash traders)
with:
1. Exact running-balance accounting invariants (in IRR, 1 Toman = 10 IRR).
2. Non-negative deposit balance enforcement with realistic NSF/bounced-debit events.
3. Pre-application history AND post-application ledger activity (to stress-test
   zero-leakage point-in-time feature extraction).
4. Macro-linked discrete-time survival hazards with right-censoring across cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Optional

import numpy as np

from src.config import DEFAULT_CONFIG, EngineConfig, MacroShockPreset, MACRO_PRESETS
from src.schemas import (
    ApplicantSegment,
    LedgerTransaction,
    LoanApplication,
    SurvivalObservation,
    TxCategory,
    TxChannel,
    TxDirection,
)


@dataclass
class SimulatedPortfolio:
    """Container for simulated Iranian BNPL applications, ledgers, and outcomes."""

    applications: list[LoanApplication]
    transactions: list[LedgerTransaction]
    outcomes: list[SurvivalObservation]
    opening_balances_irr: dict[str, int]
    observation_cutoff_ts: datetime


class _LedgerAccount:
    """Stateful single-account ledger guaranteeing exact running-balance invariants."""

    def __init__(self, applicant_id: str, opening_balance_irr: int, nsf_fee_irr: int) -> None:
        if opening_balance_irr < 0:
            raise ValueError("opening_balance_irr must be non-negative")
        self.applicant_id = applicant_id
        self.opening_balance_irr = int(opening_balance_irr)
        self.balance_irr = int(opening_balance_irr)
        self.nsf_fee_irr = int(nsf_fee_irr)
        self.transactions: list[LedgerTransaction] = []
        self._last_ts: Optional[datetime] = None
        self._tx_seq = 0

    def _monotonic_ts(self, ts: datetime) -> datetime:
        """Guarantee strictly increasing UTC timestamps so ASOF ordering is unique."""
        utc_ts = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        if self._last_ts is not None and utc_ts <= self._last_ts:
            utc_ts = self._last_ts + timedelta(seconds=1)
        self._last_ts = utc_ts
        return utc_ts

    def _next_tx_id(self) -> str:
        self._tx_seq += 1
        return f"{self.applicant_id}_TX_{self._tx_seq:05d}"

    def credit(
        self,
        ts: datetime,
        amount_irr: int,
        category: TxCategory,
        channel: TxChannel,
        counterparty_id: str,
        notes: Optional[str] = None,
    ) -> LedgerTransaction:
        amt = max(1, int(round(amount_irr)))
        ts_clean = self._monotonic_ts(ts)
        prev_bal = self.balance_irr
        new_bal = prev_bal + amt
        tx = LedgerTransaction(
            tx_id=self._next_tx_id(),
            applicant_id=self.applicant_id,
            timestamp=ts_clean,
            direction=TxDirection.CREDIT,
            amount_irr=amt,
            opening_balance_before_irr=prev_bal,
            balance_after_irr=new_bal,
            category=category,
            channel=channel,
            counterparty_id=counterparty_id,
            notes=notes,
        )
        self.balance_irr = new_bal
        self.transactions.append(tx)
        return tx

    def debit(
        self,
        ts: datetime,
        amount_irr: int,
        category: TxCategory,
        channel: TxChannel,
        counterparty_id: str,
        allow_nsf_bounce: bool = True,
        notes: Optional[str] = None,
    ) -> Optional[LedgerTransaction]:
        amt = max(1, int(round(amount_irr)))
        ts_clean = self._monotonic_ts(ts)
        prev_bal = self.balance_irr

        if prev_bal >= amt:
            new_bal = prev_bal - amt
            tx = LedgerTransaction(
                tx_id=self._next_tx_id(),
                applicant_id=self.applicant_id,
                timestamp=ts_clean,
                direction=TxDirection.DEBIT,
                amount_irr=amt,
                opening_balance_before_irr=prev_bal,
                balance_after_irr=new_bal,
                category=category,
                channel=channel,
                counterparty_id=counterparty_id,
                notes=notes,
            )
            self.balance_irr = new_bal
            self.transactions.append(tx)
            return tx

        # Insufficient funds: deposit account never goes negative.
        if allow_nsf_bounce and prev_bal > 0:
            fee = min(prev_bal, self.nsf_fee_irr)
            if fee > 0:
                new_bal = prev_bal - fee
                tx = LedgerTransaction(
                    tx_id=self._next_tx_id(),
                    applicant_id=self.applicant_id,
                    timestamp=ts_clean,
                    direction=TxDirection.DEBIT,
                    amount_irr=fee,
                    opening_balance_before_irr=prev_bal,
                    balance_after_irr=new_bal,
                    category=TxCategory.NSF_OR_BOUNCE,
                    channel=TxChannel.INTERNAL,
                    counterparty_id=counterparty_id,
                    notes=f"NSF bounce on attempted {amt} IRR ({category.value})",
                )
                self.balance_irr = new_bal
                self.transactions.append(tx)
                return tx
        return None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _month_add(year: int, month: int, offset: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + offset
    return total // 12, (total % 12) + 1


class IranCashflowSimulator:
    """Synthetic Iranian retail cashflow, circular-flow, and discrete survival generator."""

    def __init__(self, config: EngineConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.sim_cfg = config.simulator
        self.econ_cfg = config.economics

    def generate(
        self,
        n_applicants: Optional[int] = None,
        seed: Optional[int] = None,
        macro_preset_name: str = "baseline",
    ) -> SimulatedPortfolio:
        """Simulate a multi-cohort portfolio of Iranian BNPL loan applications."""
        n = n_applicants if n_applicants is not None else self.sim_cfg.n_applicants
        rng = np.random.default_rng(seed if seed is not None else self.sim_cfg.random_seed)
        macro = MACRO_PRESETS.get(macro_preset_name, MACRO_PRESETS["baseline"])

        # Observation cutoff is 3 months after the last cohort month so recent cohorts
        # experience genuine right-censoring while early cohorts are fully seasoned.
        end_y, end_m = _month_add(
            self.sim_cfg.cohort_start_year,
            self.sim_cfg.cohort_start_month,
            self.sim_cfg.n_cohorts + 2,
        )
        observation_cutoff_ts = datetime(end_y, end_m, 28, 23, 59, 59, tzinfo=timezone.utc)

        segments = list(self.sim_cfg.segment_weights.keys())
        probs = np.array([self.sim_cfg.segment_weights[s] for s in segments], dtype=float)
        probs = probs / probs.sum()

        applications: list[LoanApplication] = []
        all_transactions: list[LedgerTransaction] = []
        outcomes: list[SurvivalObservation] = []
        opening_balances: dict[str, int] = {}

        for idx in range(n):
            applicant_id = f"IRN_USR_{idx + 1:05d}"
            application_id = f"APP_{idx + 1:06d}"

            cohort_offset = int(rng.integers(0, self.sim_cfg.n_cohorts))
            c_year, c_month = _month_add(
                self.sim_cfg.cohort_start_year,
                self.sim_cfg.cohort_start_month,
                cohort_offset,
            )
            app_day = int(rng.integers(1, 28))
            app_hour = int(rng.integers(8, 21))
            application_ts = datetime(
                c_year, c_month, app_day, app_hour, int(rng.integers(0, 60)), 0, tzinfo=timezone.utc
            )

            seg_str = str(rng.choice(segments, p=probs))
            segment = ApplicantSegment(seg_str)

            # Macro inflation pressure drifts slightly upward across later cohorts
            cohort_macro_bump = 0.04 * (cohort_offset / max(1, self.sim_cfg.n_cohorts - 1))

            app, ledger, obs, opening_bal = self._simulate_single_applicant(
                rng=rng,
                applicant_id=applicant_id,
                application_id=application_id,
                application_ts=application_ts,
                observation_cutoff_ts=observation_cutoff_ts,
                segment=segment,
                macro=macro,
                cohort_macro_bump=cohort_macro_bump,
            )
            applications.append(app)
            all_transactions.extend(ledger)
            outcomes.append(obs)
            opening_balances[applicant_id] = opening_bal

        return SimulatedPortfolio(
            applications=applications,
            transactions=all_transactions,
            outcomes=outcomes,
            opening_balances_irr=opening_balances,
            observation_cutoff_ts=observation_cutoff_ts,
        )

    def _simulate_single_applicant(
        self,
        rng: np.random.Generator,
        applicant_id: str,
        application_id: str,
        application_ts: datetime,
        observation_cutoff_ts: datetime,
        segment: ApplicantSegment,
        macro: MacroShockPreset,
        cohort_macro_bump: float,
    ) -> tuple[LoanApplication, list[LedgerTransaction], SurvivalObservation, int]:
        # Segment-specific baseline economics
        base_income = float(
            rng.uniform(self.sim_cfg.min_salary_irr, self.sim_cfg.max_salary_irr)
        )
        if segment == ApplicantSegment.SALARIED_PRIME:
            base_income *= float(rng.uniform(1.05, 1.35))
            opening_bal = int(round(base_income * rng.uniform(0.6, 1.8)))
            history_days = int(rng.integers(95, self.sim_cfg.history_days + 15))
            tenor = int(rng.choice([6, 9, 12], p=[0.35, 0.30, 0.35]))
            requested_amt = int(round(base_income * rng.uniform(0.4, 1.4), -6))
        elif segment == ApplicantSegment.GIG_VOLATILE:
            base_income *= float(rng.uniform(0.85, 1.20))
            opening_bal = int(round(base_income * rng.uniform(0.25, 0.9)))
            history_days = int(rng.integers(80, self.sim_cfg.history_days + 5))
            tenor = int(rng.choice([3, 6, 9, 12], p=[0.25, 0.40, 0.25, 0.10]))
            requested_amt = int(round(base_income * rng.uniform(0.5, 1.5), -6))
        elif segment == ApplicantSegment.LOAN_STACKER:
            base_income *= float(rng.uniform(0.85, 1.15))
            opening_bal = int(round(base_income * rng.uniform(0.10, 0.45)))
            history_days = int(rng.integers(85, self.sim_cfg.history_days + 10))
            tenor = int(rng.choice([6, 9, 12], p=[0.30, 0.35, 0.35]))
            requested_amt = int(round(base_income * rng.uniform(0.9, 2.0), -6))
        elif segment == ApplicantSegment.THIN_BUFFER:
            base_income *= float(rng.uniform(0.65, 0.95))
            opening_bal = int(round(base_income * rng.uniform(0.05, 0.22)))
            history_days = int(rng.integers(40, 105))
            tenor = int(rng.choice([3, 6, 9], p=[0.35, 0.45, 0.20]))
            requested_amt = int(round(base_income * rng.uniform(0.6, 1.6), -6))
        else:  # WASH_TRADER
            base_income *= float(rng.uniform(0.45, 0.80))
            opening_bal = int(round(base_income * rng.uniform(0.08, 0.30)))
            history_days = int(rng.integers(32, 75))
            tenor = int(rng.choice([6, 9, 12], p=[0.30, 0.30, 0.40]))
            requested_amt = int(round(base_income * rng.uniform(1.8, 3.2), -6))

        requested_amt = int(
            np.clip(
                requested_amt,
                self.sim_cfg.min_requested_amount_irr,
                self.sim_cfg.max_requested_amount_irr,
            )
        )

        # Declared income exaggeration for risky / fraudulent segments
        if segment == ApplicantSegment.WASH_TRADER:
            declared_income = int(round(base_income * rng.uniform(2.5, 4.8), -5))
        elif segment == ApplicantSegment.LOAN_STACKER:
            declared_income = int(round(base_income * rng.uniform(1.15, 1.75), -5))
        else:
            declared_income = int(round(base_income * rng.uniform(0.95, 1.18), -5))

        account = _LedgerAccount(
            applicant_id=applicant_id,
            opening_balance_irr=opening_bal,
            nsf_fee_irr=self.sim_cfg.nsf_fee_irr,
        )

        start_ts = application_ts - timedelta(days=history_days)
        end_ledger_ts = application_ts + timedelta(days=self.sim_cfg.post_app_future_days)

        # Build scheduled events chronologically first, then execute on _LedgerAccount
        events: list[tuple[datetime, str, dict[str, object]]] = []
        total_days = history_days + self.sim_cfg.post_app_future_days

        # 1. Income & Subsidy deposits
        for day_idx in range(total_days):
            cur_dt = start_ts + timedelta(days=day_idx)
            is_post_app = cur_dt > application_ts

            # Monthly government Yaraneh subsidy around day 20
            if cur_dt.day == 20:
                events.append((
                    cur_dt.replace(hour=9, minute=15),
                    "credit",
                    {
                        "amount": self.sim_cfg.subsidy_amount_irr * int(rng.integers(1, 4)),
                        "category": TxCategory.SUBSIDY,
                        "channel": TxChannel.PAYA,
                        "cp": "GOV_SUBSIDY",
                    },
                ))

            # Salary or gig inflows
            if segment in (ApplicantSegment.SALARIED_PRIME, ApplicantSegment.LOAN_STACKER, ApplicantSegment.THIN_BUFFER):
                if cur_dt.day == 27:
                    # In post-app period, distressed segments occasionally suffer income disruption
                    shock_drop = is_post_app and segment in (ApplicantSegment.THIN_BUFFER, ApplicantSegment.LOAN_STACKER) and rng.random() < 0.25
                    sal_amt = int(base_income * (0.4 if shock_drop else rng.uniform(0.96, 1.04)))
                    sal_ts = cur_dt.replace(hour=10, minute=int(rng.integers(0, 50)))
                    events.append((
                        sal_ts,
                        "credit",
                        {
                            "amount": sal_amt,
                            "category": TxCategory.SALARY,
                            "channel": TxChannel.SATNA,
                            "cp": "EMP_PAYROLL_01",
                        },
                    ))
                    # Rapid 48h post-payday drain for THIN_BUFFER / LOAN_STACKER
                    if segment in (ApplicantSegment.THIN_BUFFER, ApplicantSegment.LOAN_STACKER):
                        drain_frac = float(rng.uniform(0.70, 0.94)) if segment == ApplicantSegment.THIN_BUFFER else float(rng.uniform(0.45, 0.72))
                        events.append((
                            sal_ts + timedelta(hours=float(rng.uniform(3, 30))),
                            "debit",
                            {
                                "amount": int(sal_amt * drain_frac * 0.55),
                                "category": TxCategory.ATM_CASH,
                                "channel": TxChannel.ATM,
                                "cp": "ATM_SHETAB",
                            },
                        ))
                        events.append((
                            sal_ts + timedelta(hours=float(rng.uniform(12, 42))),
                            "debit",
                            {
                                "amount": int(sal_amt * drain_frac * 0.45),
                                "category": TxCategory.P2P_OUT,
                                "channel": TxChannel.CARD_TO_CARD,
                                "cp": "FAMILY_P2P",
                            },
                        ))
            else:
                # GIG_VOLATILE or WASH_TRADER irregular P2P inflows
                p_deposit = 0.30 if segment == ApplicantSegment.GIG_VOLATILE else 0.18
                if rng.random() < p_deposit:
                    n_expected = p_deposit * 30.0
                    gig_amt = int((base_income / n_expected) * rng.uniform(0.45, 1.75))
                    events.append((
                        cur_dt.replace(hour=int(rng.integers(10, 21)), minute=int(rng.integers(0, 59))),
                        "credit",
                        {
                            "amount": max(5_000_000, gig_amt),
                            "category": TxCategory.P2P_IN,
                            "channel": TxChannel.CARD_TO_CARD,
                            "cp": f"CLIENT_P2P_{int(rng.integers(1, 25)):02d}",
                        },
                    ))

            # 2. Essential POS, Rent/Utilities & Discretionary spending
            if cur_dt.day == 2:
                rent_share = 0.24 if segment == ApplicantSegment.SALARIED_PRIME else 0.34
                rent_amt = int(base_income * rent_share * (1.0 + cohort_macro_bump))
                events.append((
                    cur_dt.replace(hour=13, minute=int(rng.integers(0, 59))),
                    "debit",
                    {
                        "amount": rent_amt,
                        "category": TxCategory.RENT_UTILITY,
                        "channel": TxChannel.PAYA,
                        "cp": "LANDLORD_RENT",
                    },
                ))

            # Daily Shaparak POS spend
            if rng.random() < 0.65:
                is_essential = rng.random() < (0.72 if segment == ApplicantSegment.THIN_BUFFER else 0.60)
                pos_amt = int((base_income * (0.28 if is_essential else 0.16) / 20.0) * rng.uniform(0.4, 1.8))
                events.append((
                    cur_dt.replace(hour=int(rng.integers(9, 22)), minute=int(rng.integers(0, 59))),
                    "debit",
                    {
                        "amount": max(1_200_000, pos_amt),
                        "category": TxCategory.POS_ESSENTIAL if is_essential else TxCategory.POS_DISCRETIONARY,
                        "channel": TxChannel.SHAPARAK_POS,
                        "cp": f"MERCHANT_{int(rng.integers(100, 999))}",
                    },
                ))

        # 3. Existing BNPL / Loan Installments & Loan Stacking behavior
        if segment == ApplicantSegment.SALARIED_PRIME:
            n_ext_loans = int(rng.choice([0, 1], p=[0.45, 0.55]))
            ext_debt_ratio = float(rng.uniform(0.05, 0.18))
        elif segment == ApplicantSegment.GIG_VOLATILE:
            n_ext_loans = int(rng.choice([1, 2], p=[0.6, 0.4]))
            ext_debt_ratio = float(rng.uniform(0.10, 0.26))
        elif segment == ApplicantSegment.LOAN_STACKER:
            n_ext_loans = int(rng.integers(3, 7))
            ext_debt_ratio = float(rng.uniform(0.36, 0.68))
        elif segment == ApplicantSegment.THIN_BUFFER:
            n_ext_loans = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
            ext_debt_ratio = float(rng.uniform(0.20, 0.42))
        else:  # WASH_TRADER
            n_ext_loans = int(rng.choice([1, 2], p=[0.5, 0.5]))
            ext_debt_ratio = float(rng.uniform(0.12, 0.30))

        bnpl_providers = ["BNPL_SNAPP", "BNPL_DIGI", "BNPL_AZKI", "BNPL_TARA", "LOAN_MELLAT", "LOAN_RESALAT"]
        chosen_providers = list(rng.choice(bnpl_providers, size=min(n_ext_loans, len(bnpl_providers)), replace=False))
        for p_idx, provider in enumerate(chosen_providers):
            repay_day = int((p_idx * 5 + rng.integers(3, 25)) % 27) + 1
            per_loan_installment = int((base_income * ext_debt_ratio) / max(1, len(chosen_providers)))
            for m_off in range(-4, 2):
                ev_day = application_ts - timedelta(days=30 * (-m_off))
                ev_ts = ev_day.replace(day=min(repay_day, 28), hour=11, minute=10 + p_idx)
                if start_ts <= ev_ts <= end_ledger_ts:
                    events.append((
                        ev_ts,
                        "debit",
                        {
                            "amount": max(2_000_000, per_loan_installment),
                            "category": TxCategory.BNPL_REPAY if str(provider).startswith("BNPL_") else TxCategory.LOAN_INSTALLMENT,
                            "channel": TxChannel.DIRECT_DEBIT,
                            "cp": str(provider),
                        },
                    ))

        # Loan stacker receives multiple new BNPL disbursements within 14d prior to application
        if segment == ApplicantSegment.LOAN_STACKER:
            n_recent_disb = int(rng.integers(2, 5))
            for k in range(n_recent_disb):
                disb_ts = application_ts - timedelta(days=float(rng.uniform(1.0, 13.0)))
                disb_amt = int(base_income * rng.uniform(0.35, 0.85))
                provider = str(bnpl_providers[k % len(bnpl_providers)])
                events.append((
                    disb_ts,
                    "credit",
                    {
                        "amount": disb_amt,
                        "category": TxCategory.BNPL_DISBURSEMENT,
                        "channel": TxChannel.PAYA,
                        "cp": provider,
                    },
                ))
                # Quickly spent on POS/P2P
                events.append((
                    disb_ts + timedelta(hours=float(rng.uniform(2, 36))),
                    "debit",
                    {
                        "amount": int(disb_amt * rng.uniform(0.75, 0.95)),
                        "category": TxCategory.POS_DISCRETIONARY,
                        "channel": TxChannel.SHAPARAK_POS,
                        "cp": f"MERCHANT_{int(rng.integers(100, 999))}",
                    },
                ))

        # 4. Circular Wash-Trading loops ("دور زدن گردش حساب") right before application
        if segment == ApplicantSegment.WASH_TRADER:
            n_loops = int(rng.integers(3, 8))
            for loop_idx in range(n_loops):
                loop_in_ts = application_ts - timedelta(days=float(rng.uniform(1.0, 24.0)))
                loop_amt = int(rng.uniform(35_000_000, 140_000_000))
                mule_cp = f"MULE_P2P_{loop_idx % 2 + 1}"
                events.append((
                    loop_in_ts,
                    "credit",
                    {
                        "amount": loop_amt,
                        "category": TxCategory.P2P_IN,
                        "channel": TxChannel.CARD_TO_CARD,
                        "cp": mule_cp,
                    },
                ))
                retention = float(
                    rng.uniform(
                        self.sim_cfg.wash_roundtrip_retention_min,
                        self.sim_cfg.wash_roundtrip_retention_max,
                    )
                )
                delay_h = float(
                    rng.uniform(
                        self.sim_cfg.wash_delay_hours_min,
                        self.sim_cfg.wash_delay_hours_max,
                    )
                )
                events.append((
                    loop_in_ts + timedelta(hours=delay_h),
                    "debit",
                    {
                        "amount": int(round(loop_amt * retention)),
                        "category": TxCategory.P2P_OUT,
                        "channel": TxChannel.CARD_TO_CARD,
                        "cp": mule_cp,
                    },
                ))

        # 5. Post-application extra distress activity (strictly > application_ts)
        if segment in (ApplicantSegment.WASH_TRADER, ApplicantSegment.THIN_BUFFER):
            # Post-application bounce or cash withdrawal spike to test zero-leakage!
            events.append((
                application_ts + timedelta(days=3, hours=12),
                "debit",
                {
                    "amount": int(max(opening_bal, base_income) * 1.5),
                    "category": TxCategory.LOAN_INSTALLMENT,
                    "channel": TxChannel.DIRECT_DEBIT,
                    "cp": "POST_APP_BOUNCE_TEST",
                },
            ))

        # Execute chronologically so running balance is strictly conserved
        events.sort(key=lambda item: item[0])
        for ev_ts, kind, payload in events:
            if kind == "credit":
                account.credit(
                    ts=ev_ts,
                    amount_irr=int(payload["amount"]),  # type: ignore[arg-type]
                    category=payload["category"],  # type: ignore[arg-type]
                    channel=payload["channel"],  # type: ignore[arg-type]
                    counterparty_id=str(payload["cp"]),
                )
            else:
                account.debit(
                    ts=ev_ts,
                    amount_irr=int(payload["amount"]),  # type: ignore[arg-type]
                    category=payload["category"],  # type: ignore[arg-type]
                    channel=payload["channel"],  # type: ignore[arg-type]
                    counterparty_id=str(payload["cp"]),
                    allow_nsf_bounce=True,
                )

        # Compute pre-application summaries from PIT transactions ONLY for true survival DGP
        pit_txs = [tx for tx in account.transactions if tx.timestamp <= application_ts]
        pit_30_cut = application_ts - timedelta(days=30)
        pit_90_cut = application_ts - timedelta(days=90)

        inflow_90 = sum(
            tx.amount_irr for tx in pit_txs
            if tx.direction == TxDirection.CREDIT and tx.timestamp >= pit_90_cut
        )
        outflow_90 = sum(
            tx.amount_irr for tx in pit_txs
            if tx.direction == TxDirection.DEBIT and tx.timestamp >= pit_90_cut
        )
        debt_30 = sum(
            tx.amount_irr for tx in pit_txs
            if tx.direction == TxDirection.DEBIT
            and tx.timestamp >= pit_30_cut
            and tx.category in (TxCategory.BNPL_REPAY, TxCategory.LOAN_INSTALLMENT)
        )
        nsf_90 = sum(
            1 for tx in pit_txs
            if tx.category == TxCategory.NSF_OR_BOUNCE and tx.timestamp >= pit_90_cut
        )
        bal_asof = pit_txs[-1].balance_after_irr if pit_txs else opening_bal

        monthly_obs_income = max(inflow_90 / 3.0, 1_000_000.0)
        proposed_inst = (
            requested_amt * (1.0 + self.econ_cfg.monthly_financing_markup_rate * tenor) / tenor
        )
        dstir = (debt_30 + proposed_inst) / monthly_obs_income
        daily_spend = max(outflow_90 / 90.0, 200_000.0)
        buf_days = bal_asof / daily_spend
        net_margin = (inflow_90 - outflow_90) / max(inflow_90, 1.0)

        # Simulate true discrete-time survival outcomes up to observation cutoff
        months_available = max(
            1,
            (observation_cutoff_ts.year - application_ts.year) * 12
            + (observation_cutoff_ts.month - application_ts.month),
        )
        max_observable_period = min(tenor, months_available)

        # Macro inflation real-income compression term
        inflation_gap = max(
            0.0,
            macro.annual_inflation_rate * (1.0 - macro.wage_indexation_ratio) + cohort_macro_bump,
        )

        event_observed = False
        event_period = max_observable_period
        for t in range(1, max_observable_period + 1):
            # Baseline BNPL duration curve: early FPD elevation at t=1,2 then decay
            dur_effect = (
                math.log(self.sim_cfg.early_fpd_hump_multiplier) if t <= 2
                else -self.sim_cfg.seasoning_decay_rate * (t - 2)
            )
            seg_risk = {
                ApplicantSegment.SALARIED_PRIME: -1.10,
                ApplicantSegment.GIG_VOLATILE: -0.25,
                ApplicantSegment.LOAN_STACKER: 0.70,
                ApplicantSegment.THIN_BUFFER: 0.55,
                ApplicantSegment.WASH_TRADER: 1.65 if t <= 2 else 0.85,
            }[segment]

            logit_h = (
                -4.15
                + dur_effect
                + seg_risk
                + 2.35 * min(dstir, 1.5)
                - 0.045 * min(buf_days, 45.0)
                - 1.15 * max(min(net_margin, 0.5), -0.8)
                + 0.42 * min(nsf_90, 6)
                + 1.30 * inflation_gap * (1.0 + 0.08 * t)
            )
            h_t = float(np.clip(_sigmoid(logit_h), 0.001, 0.85))
            if rng.random() < h_t:
                event_observed = True
                event_period = t
                break

        lgd = 0.0
        if event_observed:
            lgd = float(
                np.clip(
                    rng.normal(self.sim_cfg.lgd_mean * macro.lgd_uplift_multiplier, self.sim_cfg.lgd_std),
                    0.20,
                    0.95,
                )
            )

        app = LoanApplication(
            application_id=application_id,
            applicant_id=applicant_id,
            application_ts=application_ts,
            requested_amount_irr=requested_amt,
            requested_tenor_months=tenor,
            declared_monthly_income_irr=declared_income,
            merchant_category=str(
                rng.choice(["DIGITAL_RETAIL", "HOME_APPLIANCES", "TRAVEL_BNPL", "MEDICAL_INSTALLMENT"])
            ),
            account_tenure_days=history_days,
            sim_segment=segment,
        )
        obs = SurvivalObservation(
            application_id=application_id,
            applicant_id=applicant_id,
            application_ts=application_ts,
            tenor_months=tenor,
            event_observed=event_observed,
            event_period=event_period,
            first_payment_default=bool(event_observed and event_period == 1),
            lgd_realized=lgd,
            vintage_month=f"{application_ts.year:04d}-{application_ts.month:02d}",
        )
        return app, account.transactions, obs, opening_bal
