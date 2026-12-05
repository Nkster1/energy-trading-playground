"""Probabilistic spike price classifier.

Predicts P(price_t > θ_t | X_t) where θ_t is a rolling regime-relative p90 threshold.

The rolling threshold θ_t = rolling_90d_p90(price, t) shifted 24h ensures "spike" means
"expensive relative to current regime" rather than "expensive by absolute historical standards".
Class balance remains ≈10% positive by construction.

Feature set (all 24h-lagged — NO raw current-hour values):
  - residual_demand_da = demand − solar − wind_onshore − wind_offshore (lag-24)
  - wind_speed_100m_da from DE_LU NWP parquet (lag-24)
  - cloudcover_da from DE_LU NWP parquet (lag-24)
  - sin_hour, cos_hour of the TARGET hour (known in advance)
  - sin_doy, cos_doy of the target date
  - dow_sin, dow_cos of the target date
  - residual_demand_rolling7d_da = 7-day rolling mean of residual_demand, shifted 24h

Two classifier backends:
  - "logistic": LogisticRegressionCV (L2 regularised, class_weight="balanced")
  - "xgboost":  XGBClassifier (scale_pos_weight=9, eval_metric="aucpr")
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier  # type: ignore[import-untyped]
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False


class SpikePriceClassifier:
    """Probabilistic spike classifier: P(price_t > rolling_p90_theta | X_t).

    Uses a rolling 90-day p90 threshold (shifted 24h) as the regime-relative
    spike definition. Trained on NWP + residual demand features, all lagged 24h.

    Parameters
    ----------
    model_type:
        "logistic" for LogisticRegressionCV or "xgboost" for XGBClassifier.
    rolling_window_hours:
        Rolling window length in hours for the p90 threshold (default 90*24 = 2160).
    threshold_quantile:
        Quantile used to define "spike" (default 0.90).
    """

    def __init__(
        self,
        model_type: str = "logistic",
        rolling_window_hours: int = 90 * 24,
        threshold_quantile: float = 0.90,
    ) -> None:
        if model_type not in ("logistic", "xgboost"):
            raise ValueError(f"model_type must be 'logistic' or 'xgboost', got {model_type!r}")
        if not (0.0 < threshold_quantile < 1.0):
            raise ValueError(f"threshold_quantile must be in (0, 1), got {threshold_quantile}")
        self.model_type = model_type
        self.rolling_window_hours = rolling_window_hours
        self.threshold_quantile = threshold_quantile

        self._model: LogisticRegressionCV | object | None = None
        self._scaler: StandardScaler | None = None
        self._threshold: float | None = None
        self._feature_names: list[str] | None = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Rolling threshold computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_rolling_threshold(
        price: pl.Series,
        rolling_window_hours: int,
        threshold_quantile: float,
        shift_hours: int = 24,
    ) -> pl.Series:
        """Compute rolling p90 threshold, shifted by shift_hours to prevent leakage.

        Parameters
        ----------
        price:
            Price series (Polars Series).
        rolling_window_hours:
            Rolling window length in hours.
        threshold_quantile:
            Quantile for the threshold.
        shift_hours:
            How many hours to shift the result forward (default 24, for day-ahead).

        Returns
        -------
        Polars Series of threshold values, same length as price.
        """
        theta = (
            price.rolling_quantile(
                quantile=threshold_quantile,
                window_size=rolling_window_hours,
                min_samples=max(1, rolling_window_hours // 10),
            )
            .shift(shift_hours)
        )
        return theta

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pl.DataFrame,
        price_col: str,
        feature_cols: list[str],
    ) -> "SpikePriceClassifier":
        """Fit on training data. Computes rolling threshold internally.

        Parameters
        ----------
        df:
            Polars DataFrame with at minimum price_col and all feature_cols.
            Must be sorted by time ascending.
        price_col:
            Column name for the price to be predicted as spike/non-spike.
        feature_cols:
            List of feature column names (all must be 24h-lagged, i.e. _da suffix
            for NWP columns).

        Returns
        -------
        self (for chaining).
        """
        # Compute rolling threshold on training data only
        theta = self.compute_rolling_threshold(
            df[price_col],
            rolling_window_hours=self.rolling_window_hours,
            threshold_quantile=self.threshold_quantile,
            shift_hours=24,
        )

        # Store the last valid threshold value as the fitted threshold
        theta_np = theta.to_numpy()
        valid_mask_theta = np.isfinite(theta_np)
        if valid_mask_theta.sum() == 0:
            raise ValueError("No valid threshold values computed — check rolling_window_hours vs data length")
        self._threshold = float(theta_np[valid_mask_theta][-1])

        # Compute binary spike labels
        price_np = df[price_col].to_numpy().astype(float)
        labels = (price_np > theta_np).astype(int)

        # Build feature matrix
        X = df.select(feature_cols).to_numpy().astype(float)

        # Drop rows where any feature is NaN OR threshold is NaN (start of series lag)
        valid_rows = np.isfinite(X).all(axis=1) & valid_mask_theta & np.isfinite(price_np)
        X_clean = X[valid_rows]
        y_clean = labels[valid_rows]

        if len(X_clean) == 0:
            raise ValueError("No valid training rows after dropping NaN features")

        self._feature_names = list(feature_cols)

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)
        self._scaler = scaler

        # Fit model
        if self.model_type == "logistic":
            model: LogisticRegressionCV | object = LogisticRegressionCV(
                Cs=10,
                cv=5,
                class_weight="balanced",
                max_iter=500,
                scoring="average_precision",
                n_jobs=-1,
                random_state=42,
            )
            model.fit(X_scaled, y_clean)
        else:
            if not _HAS_XGBOOST:
                raise ImportError("xgboost is not installed — pip install xgboost")
            model = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                scale_pos_weight=9,
                eval_metric="aucpr",
                use_label_encoder=False,
                verbosity=0,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_scaled, y_clean)

        self._model = model
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # predict_proba
    # ------------------------------------------------------------------

    def predict_proba(self, df: pl.DataFrame, feature_cols: list[str]) -> NDArray[np.float64]:
        """Returns spike probability for each row. Shape: (n_rows,).

        Parameters
        ----------
        df:
            Polars DataFrame with the same feature_cols used during fit().
        feature_cols:
            Feature column names (must match those used in fit()).

        Returns
        -------
        1-D np.ndarray of float64 in [0, 1]. NaN for rows with NaN features.
        """
        if not self._is_fitted or self._model is None or self._scaler is None:
            raise RuntimeError("Call fit() before predict_proba()")

        X = df.select(feature_cols).to_numpy().astype(float)
        n = len(X)
        proba = np.full(n, np.nan, dtype=float)

        valid_rows = np.isfinite(X).all(axis=1)
        if valid_rows.sum() > 0:
            X_valid = self._scaler.transform(X[valid_rows])
            if self.model_type == "logistic":
                # LogisticRegressionCV: column 1 is P(spike=1)
                proba[valid_rows] = self._model.predict_proba(X_valid)[:, 1]  # type: ignore[union-attr]
            else:
                proba[valid_rows] = self._model.predict_proba(X_valid)[:, 1]

        return proba

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def threshold_(self) -> float:
        """The p90 threshold fitted on training data (last rolling value)."""
        if self._threshold is None:
            raise RuntimeError("Call fit() before accessing threshold_")
        return self._threshold

    @property
    def feature_importances_(self) -> dict[str, float]:
        """LR: |coef| / sum(|coef|). XGB: gain-normalised importances."""
        if not self._is_fitted or self._model is None or self._feature_names is None:
            raise RuntimeError("Call fit() before accessing feature_importances_")

        if self.model_type == "logistic":
            coefs = np.abs(self._model.coef_[0])  # type: ignore[union-attr]
            total = coefs.sum()
            if total == 0:
                total = 1.0
            importances = coefs / total
        else:
            # XGBoost: use gain importance (normalised to sum to 1)
            raw: dict[str, float] = self._model.get_booster().get_score(importance_type="gain")  # type: ignore[union-attr]
            total = sum(raw.values()) or 1.0
            # Map feature names (f0, f1, ...) back to actual names
            importances = np.zeros(len(self._feature_names), dtype=float)
            for key, val in raw.items():
                # XGBoost default feature names are "f0", "f1", ...
                idx = int(key[1:])  # strip "f" prefix
                importances[idx] = val / total

        return {name: float(imp) for name, imp in zip(self._feature_names, importances)}

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted
