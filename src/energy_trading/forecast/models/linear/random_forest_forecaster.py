"""
RandomForestForecaster — Direct Multi-Step forecaster using sklearn RandomForestRegressor.

Architecture mirrors RidgeForecaster:
  - One RandomForestRegressor model per forecast horizon step h = 1..max_horizon
  - Features built by an injected ``feature_builder`` callable
  - No scaler needed (trees are scale-invariant)

Default feature builder (same as RidgeForecaster):
  sin/cos hour-of-day, sin/cos day-of-year, lag-24h target,
  lag-168h target, rolling-7-day mean of target.

Target data format expected by fit():
  Polars DataFrame with columns ``ds`` (Datetime) + ``<quantity_name>``
  where quantity_name is set at construction time.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestRegressor

from energy_trading.forecast.models.base import ForecastResult, IForecaster

# ---------------------------------------------------------------------------
# Default feature builder (shared with RidgeForecaster)
# ---------------------------------------------------------------------------


def _default_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Build the default feature set for a time-series DataFrame.

    Input:  df with columns ``ds`` (Datetime) and ``<target_col>`` (Float64)
    Output: df augmented with feature columns (original columns preserved)

    Features:
      hour_sin, hour_cos  — cyclic hour-of-day  (captures daily cycle)
      doy_sin, doy_cos    — cyclic day-of-year   (captures annual seasonality)
      lag_24              — lag-24h target       (daily regime persistence)
      lag_168             — lag-168h target      (weekly pattern)
      rolling_7d_mean     — 7-day trailing mean  (recent level compression)
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
    )


# ---------------------------------------------------------------------------
# RandomForestForecaster
# ---------------------------------------------------------------------------


class RandomForestForecaster(IForecaster):
    """Direct multi-step Random Forest forecaster.

    Trains one RandomForestRegressor per forecast horizon step h=1..max_horizon.
    Features are built by the injected ``feature_builder`` callable.
    No feature scaling is applied (trees are scale-invariant).

    Args:
        quantity_name:   Name of the target column in the training DataFrame.
        max_horizon:     Maximum horizon steps to train models for.
        freq:            Time frequency string (e.g. "1h").
        feature_builder: Callable ``(df, target_col) -> df`` that adds feature
                         columns to the input DataFrame. If None, the default
                         builder (sin/cos hour, sin/cos doy, lag-24, lag-168,
                         rolling-7d mean) is used.
        n_estimators:    Number of trees per model. Default: 100.
        max_depth:       Maximum depth of each tree. Default: None (unlimited).
        min_samples_leaf: Minimum samples per tree leaf. Default: 1.
        max_features:    Number/fraction of features to consider per split. Default: 1.0.
        max_samples:     Optional bootstrap sample size per tree. Default: None.
        n_jobs:          Number of parallel jobs for fitting. Default: -1 (all CPUs).
        random_state:    Random seed for reproducibility. Default: 42.
        model_name_override: Optional label for the model.
    """

    def __init__(
        self,
        quantity_name: str,
        max_horizon: int = 38,
        freq: str = "1h",
        feature_builder: Callable[[pl.DataFrame, str], pl.DataFrame] | None = None,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: float | int | str | None = 1.0,
        max_samples: float | int | None = None,
        n_jobs: int = -1,
        random_state: int = 42,
        model_name_override: str | None = None,
    ) -> None:
        self.quantity_name = quantity_name
        self.max_horizon = max_horizon
        self.freq = freq
        self.feature_builder = feature_builder or _default_feature_builder
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = random_state
        self._model_name_override = model_name_override

        # Populated after fit()
        self._models: list[RandomForestRegressor] = []
        self._feature_names: list[str] = []
        self._last_window: pl.DataFrame | None = None  # last rows (post feature-build) for predict()
        self._last_window_raw: pl.DataFrame | None = None  # last rows (pre feature-build) for predict()
        self._is_fitted: bool = False

    @property
    def model_name(self) -> str:
        if self._model_name_override:
            return self._model_name_override
        return f"RandomForest(H={self.max_horizon},n={self.n_estimators})"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_features(self, df: pl.DataFrame) -> pl.DataFrame:
        """Apply the feature builder and return the resulting DataFrame."""
        return self.feature_builder(df, self.quantity_name)

    def _extract_feature_matrix(self, df: pl.DataFrame, feature_names: list[str]) -> np.ndarray:
        """Extract feature matrix from a DataFrame that already has feature columns."""
        return df.select(feature_names).to_numpy().astype(np.float64)

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def fit(self, train_df: pl.DataFrame) -> None:
        """Train one RandomForestRegressor per horizon step.

        Rows with NaN in any feature column are dropped (due to lags at series start).
        """
        # Ensure sorted
        df = train_df.sort("ds")

        # Build features
        df = self._build_features(df)

        # Determine which feature columns were produced
        base_cols = {"ds", self.quantity_name}
        feature_names = [c for c in df.columns if c not in base_cols]
        self._feature_names = feature_names

        # Drop NaN rows (lag / rolling NaN at series start)
        df_clean = df.drop_nulls(subset=[*feature_names, self.quantity_name])

        y_all = df_clean[self.quantity_name].to_numpy().astype(np.float64)
        x_all = self._extract_feature_matrix(df_clean, feature_names)

        n = len(df_clean)

        self._models = []

        for h in range(1, self.max_horizon + 1):
            # For horizon h, training pair is (X[i], y[i+h]) for i = 0..n-h-1
            if n <= h:
                raise ValueError(
                    f"Insufficient training data ({n} rows) for horizon h={h}. "
                    f"Need at least {h + 1} rows."
                )
            x_h = x_all[: n - h]
            y_h = y_all[h:]

            # Remove rows where features have NaN (safety check)
            valid_mask = np.isfinite(x_h).all(axis=1) & np.isfinite(y_h)
            x_h = x_h[valid_mask]
            y_h = y_h[valid_mask]

            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_samples=self.max_samples,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            model.fit(x_h, y_h)
            self._models.append(model)

        # Store the last max(168, max_horizon) rows for use in predict().
        # _last_window_raw keeps the input columns (including any NWP source columns)
        # before feature building, so predict() can rebuild features correctly.
        tail_size = max(168, self.max_horizon)
        self._last_window = df.tail(tail_size)
        self._last_window_raw = train_df.sort("ds").tail(tail_size)
        self._is_fitted = True

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:  # noqa: ARG002
        """Generate multi-step forecast using the DMS (Direct Multi-Step) strategy.

        Each horizon model h was trained with features computed at the **forecast origin**
        (not at the target timestamp). At prediction time, features are also computed at
        the forecast origin — the last known row in the training window.

        Returns a ForecastResult with columns ``ds`` and ``<quantity_name>``.
        """
        if not self._is_fitted:
            raise ValueError("Must call fit() before predict()")
        if horizon > self.max_horizon:
            raise ValueError(
                f"Requested horizon {horizon} > max_horizon {self.max_horizon}. "
                "Retrain with a larger max_horizon."
            )

        # Build future timestamps from the last ds in the training window
        ds_dtype = self._last_window["ds"].dtype
        last_ts = self._last_window["ds"][-1]

        future_ds = pl.datetime_range(
            start=last_ts + pl.duration(hours=1),
            end=last_ts + pl.duration(hours=horizon),
            interval="1h",
            eager=True,
        ).cast(ds_dtype)

        # Build features at the forecast ORIGIN (last row of training window).
        # Use the raw window (pre-feature-build) so NWP source columns are available.
        # Same DMS strategy as RidgeForecaster.
        raw_window = self._last_window_raw if self._last_window_raw is not None else self._last_window.select(["ds", self.quantity_name])
        origin_df = self._build_features(raw_window)
        origin_features = origin_df.tail(1).select(self._feature_names).to_numpy().astype(np.float64)

        # Replace NaN features with 0
        if not np.isfinite(origin_features).all():
            origin_features = np.where(np.isfinite(origin_features), origin_features, 0.0)

        # Run all horizon models on the same origin feature vector
        predictions = []
        for h in range(1, horizon + 1):
            y_pred = float(self._models[h - 1].predict(origin_features)[0])
            predictions.append(y_pred)

        forecast_df = pl.DataFrame({
            "ds": future_ds,
            self.quantity_name: predictions,
        })

        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
        )
