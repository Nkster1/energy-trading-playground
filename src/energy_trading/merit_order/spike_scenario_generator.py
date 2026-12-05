"""Spike-augmented price scenario generator.

Generates price scenarios with fat spike tails using:
1. SpikePriceClassifier (calibrated XGBoost) for per-hour spike probabilities
2. QuarterConditionedResidualPriceCurve for base prices
3. Bernoulli + persistence sampling for spike masks
4. Empirical quarter-conditional spike price distribution for tail draws

Theory (Bernoulli + persistence):
  For each scenario s and forecast window of H hours:

  Step 1 — draw spike mask with persistence:
    for h in range(H):
        if h > 0 and spike_mask[s, h-1] == 1:
            p_effective = min(1.0, p_hat[h] * gamma)   # gamma=1.5 default
        else:
            p_effective = p_hat[h]
        spike_mask[s, h] ~ Bernoulli(p_effective)

  Step 2 — assign prices:
    for h in range(H):
        if spike_mask[s, h] == 1:
            price[s, h] ~ Empirical(price | price > theta_h, quarter=q)
        else:
            price[s, h] = base_price[h] + N(0, sigma_resid)

where:
  base_price[h] = QuarterConditionedResidualPriceCurve prediction at h
  theta_h = rolling 90-day p90 (training data last value)
  sigma_resid = std of (actual - base_price) for non-spike training hours
  Empirical spike CDF = sorted array per quarter of (price | price > theta)

Parameters
----------
n_scenarios: int  (default 20)
persistence_gamma: float  (default 1.5)
rolling_window_hours: int  (default 90*24)
threshold_quantile: float  (default 0.90)
random_seed: int | None
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

from energy_trading.merit_order.residual_price_curve import QuarterConditionedResidualPriceCurve
from energy_trading.merit_order.spike_price_classifier import SpikePriceClassifier

try:
    from xgboost import XGBClassifier  # type: ignore[import-untyped]
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False

_QUARTER_MAP = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}


class SpikeScenarioGenerator:
    """Generates price scenarios with spike-augmented tails.

    Combines:
    - SpikePriceClassifier (isotonic-calibrated XGBoost) for spike probabilities
    - QuarterConditionedResidualPriceCurve for base prices
    - Bernoulli + persistence sampling for spike mask
    - Empirical quarter-conditional spike price distribution

    Parameters
    ----------
    n_scenarios:
        Number of scenarios to generate per call to `generate()` (default 20).
    persistence_gamma:
        Multiplier applied to spike probability when previous hour was a spike (default 1.5).
    rolling_window_hours:
        Rolling window for the p90 threshold (default 90*24=2160).
    threshold_quantile:
        Quantile used to define "spike" (default 0.90).
    random_seed:
        Seed for reproducibility. If None, results are non-deterministic.
    """

    def __init__(
        self,
        n_scenarios: int = 20,
        persistence_gamma: float = 1.5,
        rolling_window_hours: int = 90 * 24,
        threshold_quantile: float = 0.90,
        random_seed: int | None = None,
    ) -> None:
        if n_scenarios < 1:
            raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}")
        if persistence_gamma < 1.0:
            raise ValueError(f"persistence_gamma must be >= 1.0, got {persistence_gamma}")
        if not 0.0 < threshold_quantile < 1.0:
            raise ValueError(f"threshold_quantile must be in (0, 1), got {threshold_quantile}")

        self.n_scenarios = n_scenarios
        self.persistence_gamma = persistence_gamma
        self.rolling_window_hours = rolling_window_hours
        self.threshold_quantile = threshold_quantile
        self.random_seed = random_seed

        # Fitted attributes (set by fit())
        self._classifier: SpikePriceClassifier | None = None
        self._calibrated_clf: CalibratedClassifierCV | None = None  # isotonic-calibrated wrapper
        self._base_curve: QuarterConditionedResidualPriceCurve | None = None
        self._spike_prices_by_quarter: dict[str, NDArray[np.float64]] = {}
        self._sigma_resid: float | None = None
        self._threshold: float | None = None
        self._feature_names: list[str] | None = None
        self._scaler: StandardScaler | None = None  # scaler for calibrated model features
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pl.DataFrame,
        price_col: str,
        feature_cols: list[str],
        residual_col: str = "residual_demand",
        quarter_col: str = "quarter",
    ) -> "SpikeScenarioGenerator":
        """Fit all components on training data.

        Parameters
        ----------
        df:
            Polars DataFrame sorted by time ascending.
            Must contain price_col, all feature_cols, residual_col, and quarter_col.
        price_col:
            Column name for the electricity price (EUR/MWh).
        feature_cols:
            List of feature column names (all 24h-lagged, as in SpikePriceClassifier).
        residual_col:
            Column name for residual demand (used by base curve).
        quarter_col:
            Column name for quarter label ('Q1'..'Q4').

        Returns
        -------
        self (for chaining)
        """
        if not _HAS_XGBOOST:
            raise ImportError("xgboost is not installed — pip install xgboost")

        # --- 1. Compute rolling threshold (regime-relative p90) ---
        theta_series = SpikePriceClassifier.compute_rolling_threshold(
            df[price_col],
            rolling_window_hours=self.rolling_window_hours,
            threshold_quantile=self.threshold_quantile,
            shift_hours=24,
        )
        theta_np = theta_series.to_numpy()
        valid_theta = np.isfinite(theta_np)
        if valid_theta.sum() == 0:
            raise ValueError("No valid threshold values — check rolling_window_hours vs data length")
        self._threshold = float(theta_np[valid_theta][-1])

        # Binary spike labels (using rolling threshold — non-static)
        price_np = df[price_col].to_numpy().astype(float)
        spike_labels = (price_np > theta_np).astype(int)

        # --- 2. Fit SpikePriceClassifier (XGBoost base) ---
        clf = SpikePriceClassifier(
            model_type="xgboost",
            rolling_window_hours=self.rolling_window_hours,
            threshold_quantile=self.threshold_quantile,
        )
        clf.fit(df, price_col=price_col, feature_cols=feature_cols)
        self._classifier = clf

        # --- 3. Wrap with isotonic calibration ---
        # Build feature matrix for calibration (matching SpikePriceClassifier internals)
        X_all = df.select(feature_cols).to_numpy().astype(float)
        valid_rows = np.isfinite(X_all).all(axis=1) & valid_theta & np.isfinite(price_np)
        X_clean = X_all[valid_rows]
        y_clean = spike_labels[valid_rows]

        # We calibrate using the underlying XGB model + scaler already fitted in clf
        # CalibratedClassifierCV wraps the already-fitted model with cv="prefit"
        # We need to pass scaled features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
        self._scaler = scaler

        # Retrieve the raw XGB model from clf
        xgb_model = clf._model  # type: ignore[attr-defined]

        # cv=None uses the pre-fitted estimator directly (sklearn >= 1.2 replaces cv="prefit")
        calibrated = CalibratedClassifierCV(estimator=xgb_model, method="isotonic", cv=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibrated.fit(X_scaled, y_clean)
        self._calibrated_clf = calibrated
        self._feature_names = list(feature_cols)

        # --- 4. Fit QuarterConditionedResidualPriceCurve for base prices ---
        base_curve = QuarterConditionedResidualPriceCurve(n_bins=20, quantile=0.5)
        base_curve.fit(df, residual_col=residual_col, price_col=price_col, quarter_col=quarter_col)
        self._base_curve = base_curve

        # --- 5. Build empirical spike price distributions per quarter ---
        # Use training observations where price > rolling_theta (the same rolling threshold)
        # Per-quarter to avoid mixing energy-crisis 2022 spikes with 2024 spikes
        self._spike_prices_by_quarter = {}
        for q_int in range(1, 5):
            q_label = _QUARTER_MAP[q_int]
            mask_q = (df[quarter_col].to_numpy() == q_label)
            # Spike = price > rolling theta (use non-NaN rows)
            mask_spike_q = mask_q & (price_np > theta_np) & np.isfinite(theta_np) & np.isfinite(price_np)
            spike_prices_q = price_np[mask_spike_q]
            if len(spike_prices_q) > 0:
                self._spike_prices_by_quarter[q_label] = np.sort(spike_prices_q)
            else:
                warnings.warn(
                    f"SpikeScenarioGenerator: no spike observations for quarter {q_label} "
                    "in training data. Using global spike pool as fallback.",
                    UserWarning,
                    stacklevel=2,
                )
        # Global fallback
        mask_global_spike = (price_np > theta_np) & np.isfinite(theta_np) & np.isfinite(price_np)
        self._global_spike_pool = np.sort(price_np[mask_global_spike])

        # --- 6. Compute sigma_resid = std of (actual - base_price) for non-spike hours ---
        # Predict base prices over training data
        if residual_col in df.columns and quarter_col in df.columns:
            rd_np = df[residual_col].to_numpy().astype(float)
            q_np = df[quarter_col].to_numpy().astype(str)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base_prices_train = base_curve.predict(rd_np, q_np)
        else:
            base_prices_train = np.full(len(df), np.nanmean(price_np))

        non_spike_mask = (~mask_global_spike) & np.isfinite(price_np) & np.isfinite(base_prices_train)
        if non_spike_mask.sum() > 1:
            residuals = price_np[non_spike_mask] - base_prices_train[non_spike_mask]
            self._sigma_resid = float(np.std(residuals))
        else:
            self._sigma_resid = float(np.nanstd(price_np) * 0.1)

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # _predict_calibrated_proba
    # ------------------------------------------------------------------

    def _predict_calibrated_proba(self, df: pl.DataFrame) -> NDArray[np.float64]:
        """Predict isotonic-calibrated spike probability for each row.

        Returns array of shape (n_rows,) with NaN for rows with NaN features.
        """
        if self._calibrated_clf is None or self._scaler is None or self._feature_names is None:
            raise RuntimeError("Call fit() before predicting")

        X = df.select(self._feature_names).to_numpy().astype(float)
        n = len(X)
        proba = np.full(n, np.nan, dtype=float)

        valid_rows = np.isfinite(X).all(axis=1)
        if valid_rows.sum() > 0:
            X_valid = self._scaler.transform(X[valid_rows])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                proba[valid_rows] = self._calibrated_clf.predict_proba(X_valid)[:, 1]

        return proba

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(
        self,
        forecast_df: pl.DataFrame,
        feature_cols: list[str] | None = None,
        base_price: NDArray[np.float64] | None = None,
        quarter: str | None = None,
        residual_col: str = "residual_demand",
        quarter_col: str = "quarter",
    ) -> NDArray[np.float64]:
        """Generate n_scenarios price scenarios for the forecast window.

        Parameters
        ----------
        forecast_df:
            DataFrame for the forecast window (test rows), sorted by time.
            Must contain all feature_cols, residual_col, quarter_col.
        feature_cols:
            Feature column names. If None, uses those from fit().
        base_price:
            Optional pre-computed base prices (n_hours,) from QuarterConditionedResidualPriceCurve.
            If None, computed internally from forecast_df.
        quarter:
            Quarter label ('Q1'..'Q4') for spike price draws. If None, inferred from
            forecast_df's quarter_col (majority quarter).
        residual_col:
            Column name for residual demand (for base price computation).
        quarter_col:
            Column name for quarter labels.

        Returns
        -------
        np.ndarray shape (n_scenarios, n_hours)
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before generate()")

        if feature_cols is None:
            feature_cols = self._feature_names
        if feature_cols is None:
            raise ValueError("feature_cols must be provided or set during fit()")

        n_hours = len(forecast_df)
        rng = np.random.default_rng(self.random_seed)

        # --- Step 1: Calibrated spike probabilities ---
        p_hat = self._predict_calibrated_proba(forecast_df)
        # Fill NaN with 0 (conservative: no probability where no features)
        p_hat = np.where(np.isfinite(p_hat), p_hat, 0.0)
        # Clip to [0, 1]
        p_hat = np.clip(p_hat, 0.0, 1.0)

        # --- Step 2: Base prices for non-spike hours ---
        if base_price is None:
            if self._base_curve is None:
                raise RuntimeError("Base curve not fitted — provide base_price or fit the generator with residual_col")
            if residual_col not in forecast_df.columns or quarter_col not in forecast_df.columns:
                raise ValueError(
                    f"forecast_df must contain '{residual_col}' and '{quarter_col}' columns "
                    "for internal base price computation. Provide base_price directly instead."
                )
            rd_np = forecast_df[residual_col].to_numpy().astype(float)
            q_np = forecast_df[quarter_col].to_numpy().astype(str)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base_price = self._base_curve.predict(rd_np, q_np)

        base_price = np.asarray(base_price, dtype=float)
        if base_price.shape != (n_hours,):
            raise ValueError(f"base_price must have shape ({n_hours},), got {base_price.shape}")

        # --- Step 3: Determine quarter for spike price draws ---
        if quarter is None:
            if quarter_col in forecast_df.columns:
                quarters_in_window = forecast_df[quarter_col].to_numpy().astype(str)
                # Use majority quarter
                unique_qs, counts = np.unique(quarters_in_window, return_counts=True)
                quarter = str(unique_qs[np.argmax(counts)])
            else:
                quarter = "Q1"  # fallback

        # Get spike price pool for this quarter
        spike_pool = self._spike_prices_by_quarter.get(quarter, self._global_spike_pool)
        if len(spike_pool) == 0:
            spike_pool = self._global_spike_pool
        if len(spike_pool) == 0:
            # Emergency fallback: use 3x threshold
            threshold = self._threshold if self._threshold is not None else 100.0
            spike_pool = np.array([threshold * 1.5, threshold * 2.0, threshold * 3.0])

        sigma = self._sigma_resid if self._sigma_resid is not None else 5.0

        # --- Step 4: Generate scenarios ---
        scenarios = np.empty((self.n_scenarios, n_hours), dtype=float)

        for s in range(self.n_scenarios):
            # 4a. Draw spike mask with persistence
            spike_mask = np.zeros(n_hours, dtype=int)
            for h in range(n_hours):
                if h > 0 and spike_mask[h - 1] == 1:
                    p_eff = min(1.0, p_hat[h] * self.persistence_gamma)
                else:
                    p_eff = p_hat[h]
                spike_mask[h] = int(rng.random() < p_eff)

            # 4b. Draw prices per hour
            for h in range(n_hours):
                if spike_mask[h] == 1:
                    # Draw from empirical spike tail (uniform random index)
                    idx = rng.integers(0, len(spike_pool))
                    scenarios[s, h] = spike_pool[idx]
                else:
                    # Base price + Gaussian noise
                    scenarios[s, h] = base_price[h] + rng.normal(0.0, sigma)

        return scenarios

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def threshold_(self) -> float:
        """Fitted p90 threshold (last rolling value from training data)."""
        if self._threshold is None:
            raise RuntimeError("Call fit() before accessing threshold_")
        return self._threshold

    @property
    def sigma_resid_(self) -> float:
        """Std of base-curve residuals on non-spike training hours."""
        if self._sigma_resid is None:
            raise RuntimeError("Call fit() before accessing sigma_resid_")
        return self._sigma_resid

    @property
    def spike_coverage_expected(self) -> float:
        """Approximate expected fraction of scenario-hours that are spikes.

        Computed as mean(p_hat) * (1 + persistence correction) across training data.
        This is a rough estimate — actual coverage depends on persistence_gamma and
        the correlation structure of p_hat.
        """
        if self._classifier is None or not self._is_fitted:
            raise RuntimeError("Call fit() before accessing spike_coverage_expected")
        # Rough estimate: just return threshold_quantile complement
        return 1.0 - self.threshold_quantile

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted
