"""Monotonic Discrete-Time Survival Model (LightGBM + Isotonic Calibration).

Transforms longitudinal survival outcomes `(application_id, event_period, event_observed)`
into person-period hazard rows, fits a monotonically constrained LightGBM classifier,
and calibrates raw per-period hazards with grouped out-of-fold IsotonicRegression.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import DEFAULT_CONFIG, EngineConfig
from src.features.pit_features import STATIC_FEATURE_COLUMNS
from src.schemas import SurvivalCurvePoint


@dataclass
class SurvivalTrainingReport:
    """Validation and calibration metrics evaluated on out-of-time cohorts."""

    n_applications_train: int
    n_applications_val: int
    n_person_periods_train: int
    n_person_periods_val: int
    val_auc_period: float
    val_auc_loan_cumulative: float
    val_ks_loan_cumulative: float
    val_brier_uncalibrated: float
    val_brier_calibrated: float
    val_logloss_calibrated: float
    observed_default_rate_val: float
    predicted_mean_pd_val: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_applications_train": self.n_applications_train,
            "n_applications_val": self.n_applications_val,
            "n_person_periods_train": self.n_person_periods_train,
            "n_person_periods_val": self.n_person_periods_val,
            "val_auc_period": round(self.val_auc_period, 4),
            "val_auc_loan_cumulative": round(self.val_auc_loan_cumulative, 4),
            "val_ks_loan_cumulative": round(self.val_ks_loan_cumulative, 4),
            "val_brier_uncalibrated": round(self.val_brier_uncalibrated, 5),
            "val_brier_calibrated": round(self.val_brier_calibrated, 5),
            "val_logloss_calibrated": round(self.val_logloss_calibrated, 5),
            "observed_default_rate_val": round(self.observed_default_rate_val, 4),
            "predicted_mean_pd_val": round(self.predicted_mean_pd_val, 4),
        }


def compute_ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov separation between defaulters and non-defaulters."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = float(np.sum(y_sorted == 1))
    n_neg = float(np.sum(y_sorted == 0))
    if n_pos == 0.0 or n_neg == 0.0:
        return 0.0
    cdf_pos = np.cumsum(y_sorted == 1) / n_pos
    cdf_neg = np.cumsum(y_sorted == 0) / n_neg
    return float(np.max(np.abs(cdf_neg - cdf_pos)))


def expand_person_period(
    features_df: pl.DataFrame,
    outcomes_df: pl.DataFrame,
    max_horizon: int = 12,
) -> pl.DataFrame:
    """Expand loan-level PIT features & survival outcomes into person-period rows.

    Each loan i observed up to `event_period = T_i` (bounded by `max_horizon`)
    produces rows `period_t = 1..T_i` with binary indicator
    `y_event = 1` iff `event_observed and period_t == event_period`.
    """
    merged = features_df.join(
        outcomes_df.select([
            "application_id",
            "application_ts",
            "tenor_months",
            "event_observed",
            "event_period",
            "vintage_month",
        ]),
        on="application_id",
        how="inner",
    ).with_columns(
        pl.col("event_period").clip(1, max_horizon).alias("obs_periods")
    )

    expanded = (
        merged.with_columns(
            pl.int_ranges(1, pl.col("obs_periods") + 1, dtype=pl.Int32).alias("period_t")
        )
        .explode("period_t")
        .with_columns([
            pl.col("period_t").cast(pl.Float64),
            (
                pl.col("event_observed").cast(pl.Boolean)
                & (pl.col("period_t") == pl.col("obs_periods"))
            )
            .cast(pl.Int32)
            .alias("y_event"),
        ])
    )
    return expanded


class DiscreteSurvivalModel:
    """Monotonic LightGBM discrete-time hazard estimator with Isotonic calibration."""

    def __init__(self, config: EngineConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.model_cfg = config.model
        self.feature_columns: tuple[str, ...] = self.model_cfg.feature_columns
        self.monotone_constraints: list[int] = [
            int(self.model_cfg.monotone_constraints[col]) for col in self.feature_columns
        ]
        self.lgbm_model: lgb.LGBMClassifier | None = None
        self.calibrator: IsotonicRegression | None = None
        self.training_report: SurvivalTrainingReport | None = None
        self.baseline_score_distribution: np.ndarray | None = None
        self.baseline_feature_df: pl.DataFrame | None = None

    def _build_lgbm(self) -> lgb.LGBMClassifier:
        params = dict(self.model_cfg.lgbm_params)
        params["monotone_constraints"] = self.monotone_constraints
        params["monotone_constraints_method"] = "advanced"
        return lgb.LGBMClassifier(**params)

    def fit(
        self,
        features_df: pl.DataFrame,
        outcomes_df: pl.DataFrame,
    ) -> SurvivalTrainingReport:
        """Train LightGBM with grouped OOF Isotonic calibration and OOT validation."""
        # Chronological Out-of-Time split at application level
        joined_apps = (
            features_df.join(
                outcomes_df.select(["application_id", "application_ts", "event_observed", "event_period", "tenor_months", "vintage_month"]),
                on="application_id",
                how="inner",
            )
            .sort("application_ts")
        )
        n_apps = joined_apps.height
        if n_apps < 40:
            raise ValueError(f"Need at least 40 applications to train survival model, got {n_apps}")

        split_idx = max(25, int(round(n_apps * (self.model_cfg.train_fraction + self.model_cfg.calibration_fraction))))
        split_idx = min(split_idx, n_apps - 10)

        train_app_ids = joined_apps.slice(0, split_idx).select("application_id")
        val_app_ids = joined_apps.slice(split_idx, n_apps - split_idx).select("application_id")

        train_feat = features_df.join(train_app_ids, on="application_id", how="inner")
        val_feat = features_df.join(val_app_ids, on="application_id", how="inner")

        train_pp = expand_person_period(train_feat, outcomes_df, max_horizon=self.model_cfg.max_horizon_months)
        val_pp = expand_person_period(val_feat, outcomes_df, max_horizon=self.model_cfg.max_horizon_months)

        X_train = train_pp.select(list(self.feature_columns)).to_numpy().astype(np.float64)
        y_train = train_pp.get_column("y_event").to_numpy().astype(np.int32)
        groups_train = train_pp.get_column("application_id").to_numpy()

        # Grouped K-Fold OOF predictions so periods of the same loan stay in the same fold
        n_splits = min(self.model_cfg.n_cv_folds, len(np.unique(groups_train)))
        gkf = GroupKFold(n_splits=n_splits)
        oof_raw_hazard = np.zeros(len(y_train), dtype=np.float64)

        for tr_idx, cal_idx in gkf.split(X_train, y_train, groups=groups_train):
            fold_clf = self._build_lgbm()
            fold_clf.fit(X_train[tr_idx], y_train[tr_idx])
            oof_raw_hazard[cal_idx] = fold_clf.predict_proba(X_train[cal_idx])[:, 1]

        # Monotonic Isotonic calibration on OOF hazard scores
        calibrator = IsotonicRegression(y_min=1e-4, y_max=0.95, increasing=True, out_of_bounds="clip")
        calibrator.fit(oof_raw_hazard, y_train)
        self.calibrator = calibrator

        # Fit final production LightGBM on full train+cal set
        final_clf = self._build_lgbm()
        final_clf.fit(X_train, y_train)
        self.lgbm_model = final_clf

        # Evaluate on strict chronological Out-Of-Time validation cohorts
        X_val = val_pp.select(list(self.feature_columns)).to_numpy().astype(np.float64)
        y_val = val_pp.get_column("y_event").to_numpy().astype(np.int32)

        raw_val_hazard = final_clf.predict_proba(X_val)[:, 1]
        cal_val_hazard = self.calibrate_raw_hazard(raw_val_hazard)

        val_auc_period = float(roc_auc_score(y_val, cal_val_hazard)) if len(np.unique(y_val)) > 1 else 0.5
        brier_uncal = float(brier_score_loss(y_val, raw_val_hazard))
        brier_cal = float(brier_score_loss(y_val, cal_val_hazard))
        ll_cal = float(log_loss(y_val, np.clip(cal_val_hazard, 1e-6, 1.0 - 1e-6)))

        # Aggregate period hazards into cumulative loan-level PD over observed horizon
        val_pd_df = (
            val_pp.select(["application_id", "y_event"])
            .with_columns(pl.Series("hazard_cal", cal_val_hazard))
            .group_by("application_id")
            .agg([
                pl.col("y_event").max().alias("loan_defaulted"),
                (1.0 - (1.0 - pl.col("hazard_cal")).product()).alias("loan_cum_pd"),
            ])
        )
        y_loan = val_pd_df.get_column("loan_defaulted").to_numpy().astype(np.int32)
        p_loan = val_pd_df.get_column("loan_cum_pd").to_numpy().astype(np.float64)

        val_auc_loan = float(roc_auc_score(y_loan, p_loan)) if len(np.unique(y_loan)) > 1 else 0.5
        val_ks_loan = compute_ks_statistic(y_loan, p_loan)

        # Save baseline train distributions for PSI drift monitoring
        train_pds = self.predict_cumulative_pd_batch(train_feat, horizon_col="requested_tenor_months")
        self.baseline_score_distribution = train_pds
        self.baseline_feature_df = train_feat.select(list(STATIC_FEATURE_COLUMNS))

        report = SurvivalTrainingReport(
            n_applications_train=train_feat.height,
            n_applications_val=val_feat.height,
            n_person_periods_train=train_pp.height,
            n_person_periods_val=val_pp.height,
            val_auc_period=val_auc_period,
            val_auc_loan_cumulative=val_auc_loan,
            val_ks_loan_cumulative=val_ks_loan,
            val_brier_uncalibrated=brier_uncal,
            val_brier_calibrated=brier_cal,
            val_logloss_calibrated=ll_cal,
            observed_default_rate_val=float(np.mean(y_loan)),
            predicted_mean_pd_val=float(np.mean(p_loan)),
        )
        self.training_report = report
        return report

    def _require_fitted(self) -> tuple[lgb.LGBMClassifier, IsotonicRegression]:
        if self.lgbm_model is None or self.calibrator is None:
            raise RuntimeError("DiscreteSurvivalModel is not fitted yet. Call .fit() or .load() first.")
        return self.lgbm_model, self.calibrator

    def calibrate_raw_hazard(self, raw_hazard: np.ndarray) -> np.ndarray:
        _, calibrator = self._require_fitted()
        calibrated = calibrator.predict(np.asarray(raw_hazard, dtype=np.float64))
        return np.clip(calibrated, 1e-4, 0.95)

    def predict_hazard_matrix(self, X: np.ndarray) -> np.ndarray:
        """Fast vectorized calibrated hazard prediction for feature matrix matching `feature_columns`."""
        clf, _ = self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        raw = clf.predict_proba(X_arr)[:, 1]
        return self.calibrate_raw_hazard(raw)

    def build_feature_matrix_for_periods(
        self,
        pit_features: Mapping[str, float],
        max_horizon: int,
    ) -> np.ndarray:
        """Construct (max_horizon, n_features) numpy matrix for periods 1..max_horizon."""
        base_row = [
            float(pit_features.get(col, 0.0)) if col != "period_t" else 1.0
            for col in self.feature_columns
        ]
        mat = np.tile(np.array(base_row, dtype=np.float64), (max_horizon, 1))
        period_idx = self.feature_columns.index("period_t")
        mat[:, period_idx] = np.arange(1, max_horizon + 1, dtype=np.float64)
        return mat

    def predict_survival_curve(
        self,
        pit_features: Mapping[str, float],
        horizon_months: int = 12,
    ) -> list[SurvivalCurvePoint]:
        """Predict monthly calibrated hazard, survival S(t), and cumulative PD(t) for one applicant."""
        horizon = max(1, min(int(horizon_months), self.model_cfg.max_horizon_months))
        mat = self.build_feature_matrix_for_periods(pit_features, max_horizon=horizon)
        hazards = self.predict_hazard_matrix(mat)

        curve: list[SurvivalCurvePoint] = []
        survival = 1.0
        for idx, h_t in enumerate(hazards, start=1):
            h_clean = float(np.clip(h_t, 1e-4, 0.95))
            survival = survival * (1.0 - h_clean)
            curve.append(
                SurvivalCurvePoint(
                    period=idx,
                    hazard=h_clean,
                    survival_prob=float(np.clip(survival, 0.0, 1.0)),
                    cumulative_pd=float(np.clip(1.0 - survival, 0.0, 1.0)),
                )
            )
        return curve

    def predict_cumulative_pd_batch(
        self,
        features_df: pl.DataFrame,
        horizon_col: str | None = "requested_tenor_months",
        fixed_horizon: int = 12,
    ) -> np.ndarray:
        """Vectorized batch cumulative PD computation for a Polars feature DataFrame."""
        if features_df.height == 0:
            return np.empty(0, dtype=np.float64)

        max_h = self.model_cfg.max_horizon_months
        if horizon_col is not None and horizon_col in features_df.columns:
            horizons = np.clip(features_df.get_column(horizon_col).to_numpy().astype(int), 1, max_h)
        else:
            horizons = np.full(features_df.height, min(fixed_horizon, max_h), dtype=int)

        # Expand all rows across max_h periods in one vectorized tile
        static_cols_no_period = [c for c in self.feature_columns if c != "period_t"]
        period_idx = self.feature_columns.index("period_t")
        static_vals = features_df.select(static_cols_no_period).to_numpy().astype(np.float64)

        n = features_df.height
        X_full = np.empty((n * max_h, len(self.feature_columns)), dtype=np.float64)

        # Map each column into X_full cleanly
        non_period_indices = [i for i, c in enumerate(self.feature_columns) if c != "period_t"]
        repeated_static = np.repeat(static_vals, max_h, axis=0)
        X_full[:, non_period_indices] = repeated_static
        X_full[:, period_idx] = np.tile(np.arange(1, max_h + 1, dtype=np.float64), n)

        hazards = self.predict_hazard_matrix(X_full).reshape(n, max_h)
        surv_cum = np.cumprod(1.0 - hazards, axis=1)
        chosen_surv = surv_cum[np.arange(n), horizons - 1]
        return np.clip(1.0 - chosen_surv, 0.0, 1.0)

    def save(self, path: str | Path) -> Path:
        """Persist fitted survival model bundle with metadata."""
        self._require_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config,
            "lgbm_model": self.lgbm_model,
            "calibrator": self.calibrator,
            "training_report": self.training_report,
            "baseline_score_distribution": self.baseline_score_distribution,
            "baseline_feature_df": self.baseline_feature_df,
        }
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> DiscreteSurvivalModel:
        """Load persisted survival model bundle."""
        payload = joblib.load(Path(path))
        instance = cls(config=payload["config"])
        instance.lgbm_model = payload["lgbm_model"]
        instance.calibrator = payload["calibrator"]
        instance.training_report = payload["training_report"]
        instance.baseline_score_distribution = payload.get("baseline_score_distribution")
        instance.baseline_feature_df = payload.get("baseline_feature_df")
        return instance
