"""
MLForecast-based XGBoost forecaster with Direct Multi-Step strategy.

In Direct Multi-Step (DMS), H separate models are trained — one per forecast horizon.
All lag features are anchored to the forecast origin (last known value), not to each
target timestamp. This has an important consequence for lag design:

  To capture "same hour yesterday" for horizon h, you need lag-(24-h), not lag-24.
  Example: for h=6, lag-18 gives y[origin-18] = y[target-24] = same hour yesterday.

Therefore lags must densely cover [1..24] so that for every h in [1..24], lag-(24-h)
is present. The default lags=[1..24, 48, 72, 168] satisfy this for all 24 horizons.

Date features use cyclic (sin/cos) encoding so XGBoost can learn across the hour-0/23
and Monday/Sunday boundaries without treating 23 and 0 as maximally distant integers.
"""

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

from energy_trading.forecast.models.base import ForecastResult, IForecaster


def _add_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin/cos cyclic encodings for hour-of-day and day-of-week."""
    hour = df["ds"].dt.hour
    dow = df["ds"].dt.dayofweek
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


class MLForecastXGBoost(IForecaster):
    """
    MLForecast-based Direct Multi-Step XGBoost forecaster.

    Two optional mechanisms address the variance-compression problem that causes
    tree models to predict near the conditional mean and miss price spikes:

    tail_weight_alpha (option 2 — tail weighting):
        During fit, each training sample receives a weight proportional to how
        far its target price deviates from the median:
            w = 1 + alpha * |y - median(y)| / std(y)
        Alpha=0 disables weighting (uniform). Alpha=3 gives spike hours ~4x weight.

    xgb_params["objective"] = "reg:quantileerror" (option 1 — quantile loss):
        Train at a high quantile (e.g. quantile_alpha=0.80) so the model learns
        to predict the upper tail rather than the mean. The battery charges in
        the hours predicted cheapest and discharges in the hours predicted most
        expensive; a high-quantile model naturally amplifies the spread.

    Args:
        quantity_name: Name of target variable (e.g., "price")
        max_horizon: Maximum forecast horizon (H)
        freq: Time frequency (e.g., "1h")
        lags: Lag periods. Default covers full daily cycle for all horizons.
        covariate_names: Exogenous covariate column names.
        xgb_params: XGBoost hyperparameters (override defaults).
        rolling_windows: Window sizes for rolling mean/std features.
        tail_weight_alpha: Exponent for tail-upweighting. 0 = off, 3 = recommended.
        model_name_override: Optional label shown in results (auto-generated if None).
    """

    def __init__(
        self,
        quantity_name: str,
        max_horizon: int = 24,
        freq: str = "1h",
        lags: list[int] | None = None,
        covariate_names: list[str] | None = None,
        xgb_params: dict[str, Any] | None = None,
        rolling_windows: list[int] | None = None,
        tail_weight_alpha: float = 0.0,
        model_name_override: str | None = None,
    ):
        self.quantity_name = quantity_name
        self.max_horizon = max_horizon
        self.freq = freq
        # Dense daily coverage ensures lag-(24-h) is present for every horizon h in [1..24],
        # which is required to see "same hour yesterday" in a DMS model.
        self.lags = lags or list(range(1, 25)) + [48, 72, 96, 120, 144, 168, 192]
        self.covariate_names = covariate_names or []
        self.rolling_windows = rolling_windows or [24, 168]
        self.tail_weight_alpha = tail_weight_alpha
        self._model_name_override = model_name_override

        default_params: dict[str, Any] = {
            "objective": "reg:squarederror",
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 300,
            "min_child_weight": 5,
            "subsample": 0.7,
            "colsample_bytree": 0.7,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": -1,
        }
        if xgb_params:
            default_params.update(xgb_params)
        self.xgb_params = default_params

        self.model = xgb.XGBRegressor(**self.xgb_params)

        self.lag_transforms = {
            1: [RollingMean(window_size=w) for w in self.rolling_windows]
            + [RollingStd(window_size=w) for w in self.rolling_windows]
        }

        # Cyclic features added manually in _prepare_data; raw integer hour/dow excluded
        # because XGBoost treats 23 and 0 as maximally far apart.
        self.date_features = ["month"]

        self.forecaster = MLForecast(
            models=self.model,
            freq=self.freq,
            lags=self.lags,
            lag_transforms=self.lag_transforms,
            date_features=self.date_features,
        )

        self.is_fitted = False

    @property
    def model_name(self) -> str:
        if self._model_name_override:
            return self._model_name_override
        parts = [f"MLForecast-XGBoost(H={self.max_horizon})"]
        obj = self.xgb_params.get("objective", "")
        if obj == "reg:quantileerror":
            parts.append(f"q={self.xgb_params.get('quantile_alpha', '?')}")
        if self.tail_weight_alpha > 0:
            parts.append(f"tw={self.tail_weight_alpha}")
        return "+".join(parts) if len(parts) > 1 else parts[0]

    def _prepare_data(self, df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
        """Convert input data to MLForecast format and add cyclic time features."""
        if isinstance(df, pl.DataFrame):
            df = df.to_pandas()

        df_mlf = df.copy()

        if "ds" not in df_mlf.columns:
            datetime_cols = df_mlf.select_dtypes(include=["datetime64"]).columns
            if len(datetime_cols) > 0:
                df_mlf = df_mlf.rename(columns={datetime_cols[0]: "ds"})
            else:
                raise ValueError("DataFrame must have a datetime column")

        df_mlf["ds"] = pd.to_datetime(df_mlf["ds"])
        df_mlf = _add_cyclic_features(df_mlf)

        if self.quantity_name != "y":
            df_mlf = df_mlf.rename(columns={self.quantity_name: "y"})

        df_mlf["unique_id"] = "series_01"

        cyclic_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        cols = ["unique_id", "ds", "y"] + self.covariate_names + cyclic_cols
        return df_mlf[cols]

    def fit(self, train_df: pl.DataFrame) -> None:
        """Fit H XGBoost models using Direct Multi-Step strategy."""
        processed_df = self._prepare_data(train_df)

        weight_col: str | None = None
        if self.tail_weight_alpha > 0:
            # Upweight samples whose target price deviates far from the median.
            # w = 1 + alpha * |y - median(y)| / std(y)
            # Spike hours get up to (1 + alpha) times the weight of median hours.
            y = processed_df["y"].to_numpy()
            z = np.abs(y - np.median(y)) / (y.std() + 1e-8)
            processed_df = processed_df.copy()
            processed_df["_sample_weight"] = 1.0 + self.tail_weight_alpha * z
            weight_col = "_sample_weight"

        self.forecaster.fit(
            processed_df,
            max_horizon=self.max_horizon,
            static_features=[],
            weight_col=weight_col,
        )
        self.is_fitted = True

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        """Generate multi-step ahead forecast using Direct Multi-Step models."""
        if not self.is_fitted:
            raise ValueError("Must call fit() before predict()")

        if horizon > self.max_horizon:
            raise ValueError(
                f"Requested horizon {horizon} exceeds max_horizon {self.max_horizon}. Retrain with larger max_horizon."
            )

        # Build the future exogenous frame that carries cyclic features + optional covariates.
        # MLForecast needs future timestamps; infer them from the last seen date in training.
        last_ds = self.forecaster.ts.last_dates[0]
        future_dates = pd.date_range(start=last_ds, periods=horizon + 1, freq=self.freq)[1:]
        X_future = pd.DataFrame({"ds": future_dates})
        X_future = _add_cyclic_features(X_future)
        X_future["unique_id"] = "series_01"

        if self.covariate_names:
            if covariates is None:
                raise ValueError(f"Model requires future covariates: {self.covariate_names}.")

            future_covariates_pd = covariates.to_pandas() if isinstance(covariates, pl.DataFrame) else covariates
            cov_df = future_covariates_pd.copy()
            if "ds" not in cov_df.columns:
                datetime_cols = cov_df.select_dtypes(include=["datetime64"]).columns
                if len(datetime_cols) > 0:
                    cov_df = cov_df.rename(columns={datetime_cols[0]: "ds"})
            cov_df["unique_id"] = "series_01"
            X_future = X_future.merge(
                cov_df[["unique_id", "ds"] + self.covariate_names].head(horizon),
                on=["unique_id", "ds"],
                how="left",
            )

        cyclic_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
        X_future = X_future[["unique_id", "ds"] + cyclic_cols + self.covariate_names].head(horizon)

        predictions = self.forecaster.predict(h=horizon, X_df=X_future)

        # Convert to ForecastResult format
        forecast_df = predictions.copy()
        forecast_df = forecast_df.drop(columns=["unique_id"])
        forecast_df = forecast_df.rename(columns={"XGBRegressor": self.quantity_name})

        # Convert to Polars
        forecast_df_pl = pl.from_pandas(forecast_df)

        return ForecastResult(
            forecast_df=forecast_df_pl,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
        )

    def get_feature_importance(self, top_n: int = 20) -> pl.DataFrame:
        """
        Get feature importance from the first horizon's model.

        Note: MLForecast trains separate models per horizon, each may have
        different feature importances. This returns importance from horizon=1.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_fitted:
            raise ValueError("Must call fit() before get_feature_importance()")

        # Get feature names and importances from the model
        # MLForecast stores models in forecaster.models_ dict
        model = self.model
        feature_names = model.feature_names_in_
        importance = model.feature_importances_

        # Create DataFrame
        importance_df = (
            pl.DataFrame({"feature": feature_names, "importance": importance})
            .sort("importance", descending=True)
            .head(top_n)
        )

        return importance_df


_DEFAULT_QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


class MLForecastXGBoostMultiQuantile(IForecaster):
    """Multi-quantile XGBoost forecaster using one DMS model per quantile level.

    Trains one :class:`MLForecastXGBoost` per quantile alpha, then assembles their
    predictions into a :class:`ForecastResult` with quantile columns
    ``{quantity_name}_qNN``.  Monotonicity is enforced per timestamp by sorting
    the predicted quantile vector before writing to the output frame — the simple
    sort correction described in the design doc.

    The median (q50) model is also used as the point-forecast column.

    Args:
        quantity_name: Name of target variable (e.g., ``"price"``).
        quantiles: Quantile levels to train, e.g. ``(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)``.
        max_horizon: Maximum forecast horizon (H).
        freq: Time frequency string (e.g., ``"1h"``).
        lags: Lag periods passed to every per-quantile model.
        xgb_params: Additional XGBoost parameters shared across all quantile models.
        rolling_windows: Window sizes for rolling mean/std features.
    """

    def __init__(
        self,
        quantity_name: str,
        quantiles: tuple[float, ...] = _DEFAULT_QUANTILES,
        max_horizon: int = 24,
        freq: str = "1h",
        lags: list[int] | None = None,
        xgb_params: dict[str, Any] | None = None,
        rolling_windows: list[int] | None = None,
    ):
        self.quantity_name = quantity_name
        self.quantiles = tuple(sorted(quantiles))
        self.max_horizon = max_horizon
        self.freq = freq

        shared_params: dict[str, Any] = {
            "objective": "reg:quantileerror",
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 300,
            "min_child_weight": 5,
            "subsample": 0.7,
            "colsample_bytree": 0.7,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": -1,
        }
        if xgb_params:
            shared_params.update(xgb_params)
        # Remove any quantile_alpha override — we set it per model
        shared_params.pop("quantile_alpha", None)
        shared_params.pop("objective", None)

        lags_resolved = lags or [*range(1, 25), 48, 72, 96, 120, 144, 168, 192]
        rolling = rolling_windows or [24, 168]

        self._per_quantile_models: list[MLForecastXGBoost] = [
            MLForecastXGBoost(
                quantity_name=quantity_name,
                max_horizon=max_horizon,
                freq=freq,
                lags=lags_resolved,
                xgb_params={
                    **shared_params,
                    "objective": "reg:quantileerror",
                    "quantile_alpha": float(q),
                },
                rolling_windows=rolling,
            )
            for q in self.quantiles
        ]

    @property
    def model_name(self) -> str:
        q_str = ",".join(str(int(q * 100)) for q in self.quantiles)
        return f"MLForecast-XGBoost-MultiQuantile(q=[{q_str}],H={self.max_horizon})"

    def fit(self, train_df: pl.DataFrame) -> None:
        for model in self._per_quantile_models:
            model.fit(train_df)

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        quantile_arrays: list[np.ndarray] = []
        for model in self._per_quantile_models:
            result = model.predict(horizon=horizon, covariates=covariates)
            quantile_arrays.append(result.get_point_forecast().to_numpy().astype(np.float64))

        # shape: (n_quantiles, horizon) — enforce monotonicity per timestamp (column)
        q_matrix = np.vstack(quantile_arrays)  # (n_quantiles, horizon)
        q_matrix = np.sort(q_matrix, axis=0)   # sort ascending along quantile axis

        # Use q50 (or nearest available) as the point forecast
        q50_idx = _nearest_quantile_index(self.quantiles, 0.50)
        first_result = self._per_quantile_models[0].predict(horizon=horizon, covariates=covariates)
        ds_series = first_result.forecast_df["ds"]

        quantile_cols: dict[str, pl.Series] = {}
        for i, q in enumerate(self.quantiles):
            col_name = f"{self.quantity_name}_q{int(q * 100):02d}"
            quantile_cols[col_name] = pl.Series(col_name, q_matrix[i])

        forecast_df = pl.DataFrame({"ds": ds_series, self.quantity_name: q_matrix[q50_idx], **quantile_cols})

        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
        )


def _nearest_quantile_index(quantiles: tuple[float, ...], target: float) -> int:
    return int(np.argmin([abs(q - target) for q in quantiles]))
