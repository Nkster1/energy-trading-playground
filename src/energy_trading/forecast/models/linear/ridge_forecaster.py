"""
RidgeForecaster — Direct Multi-Step linear forecaster using sklearn RidgeCV.

Architecture mirrors MLForecastXGBoost:
  - One RidgeCV model per forecast horizon step h = 1..max_horizon
  - Features built by an injected ``feature_builder`` callable
  - StandardScaler applied per-horizon to avoid scale dominance

Default feature builder:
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
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from energy_trading.forecast.models.base import ForecastResult, IForecaster

# ---------------------------------------------------------------------------
# Default feature builder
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


_FEATURE_COLS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "lag_24", "lag_168", "rolling_7d_mean"]

# ---------------------------------------------------------------------------
# RidgeForecaster
# ---------------------------------------------------------------------------

class RidgeForecaster(IForecaster):
    """Direct multi-step Ridge forecaster.

    Trains one RidgeCV model per forecast horizon step h=1..max_horizon.
    Features are built by the injected ``feature_builder`` callable.
    A StandardScaler is fitted per-horizon model.

    Args:
        quantity_name: Name of the target column in the training DataFrame.
        max_horizon:   Maximum horizon steps to train models for.
        freq:          Time frequency string (e.g. "1h").
        feature_builder: Callable ``(df, target_col) -> df`` that adds feature
                         columns to the input DataFrame. If None, the default
                         builder (sin/cos hour, sin/cos doy, lag-24, lag-168,
                         rolling-7d mean) is used.
        alphas:        Alpha values for RidgeCV. Default: [0.1, 1, 10, 100].
        model_name_override: Optional label for the model.
    """

    def __init__(
        self,
        quantity_name: str,
        max_horizon: int = 38,
        freq: str = "1h",
        feature_builder: Callable[[pl.DataFrame, str], pl.DataFrame] | None = None,
        alphas: list[float] | None = None,
        model_name_override: str | None = None,
    ) -> None:
        self.quantity_name = quantity_name
        self.max_horizon = max_horizon
        self.freq = freq
        self.feature_builder = feature_builder or _default_feature_builder
        self.alphas = alphas or [0.1, 1.0, 10.0, 100.0]
        self._model_name_override = model_name_override

        # Populated after fit()
        self._models: list[RidgeCV] = []
        self._scalers: list[StandardScaler] = []
        self._feature_names: list[str] = []
        self._last_window: pl.DataFrame | None = None  # last rows (post feature-build) for predict()
        self._last_window_raw: pl.DataFrame | None = None  # last rows (pre feature-build) for predict()
        self._is_fitted: bool = False

    @property
    def model_name(self) -> str:
        if self._model_name_override:
            return self._model_name_override
        return f"RidgeCV(H={self.max_horizon},alphas={self.alphas})"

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
        """Train one RidgeCV model per horizon step.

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
        self._scalers = []

        for h in range(1, self.max_horizon + 1):
            # For horizon h, training pair is (X[i], y[i+h]) for i = 0..n-h-1
            # X: rows 0..n-h-1, y: rows h..n-1
            if n <= h:
                raise ValueError(
                    f"Insufficient training data ({n} rows) for horizon h={h}. "
                    f"Need at least {h + 1} rows."
                )
            x_h = x_all[: n - h]
            y_h = y_all[h:]

            # Remove rows where x_h has NaN (safety check)
            valid_mask = np.isfinite(x_h).all(axis=1) & np.isfinite(y_h)
            x_h = x_h[valid_mask]
            y_h = y_h[valid_mask]

            scaler = StandardScaler()
            x_h_scaled = scaler.fit_transform(x_h)

            model = RidgeCV(alphas=self.alphas, fit_intercept=True)
            model.fit(x_h_scaled, y_h)

            self._models.append(model)
            self._scalers.append(scaler)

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

        This means lag_24 = y[origin - 24], lag_168 = y[origin - 168], etc., exactly
        matching the training-time feature computation.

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
        # The feature_builder is called on the raw training window (pre-feature-build) so
        # that any additional source columns (e.g. NWP variables) are available.
        # We then extract the LAST row's feature values.
        # These same feature values are used for all horizon models — DMS shares the
        # origin feature vector across horizons but uses different learned weights.
        raw_window = self._last_window_raw if self._last_window_raw is not None else self._last_window.select(["ds", self.quantity_name])
        origin_df = self._build_features(raw_window)
        origin_features = origin_df.tail(1).select(self._feature_names).to_numpy().astype(np.float64)

        # Replace NaN features (e.g. lag not yet available) with 0
        if not np.isfinite(origin_features).all():
            origin_features = np.where(np.isfinite(origin_features), origin_features, 0.0)

        # Run all horizon models on the same origin feature vector
        predictions = []
        for h in range(1, horizon + 1):
            x_scaled = self._scalers[h - 1].transform(origin_features)
            y_pred = float(self._models[h - 1].predict(x_scaled)[0])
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
