"""SARIMAX forecaster with optional lagged exogenous covariates."""

import time

import polars as pl
import pandas as pd
import numpy as np
from statsforecast.models import AutoARIMA, ARIMA

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.utils import future_timestamps
from energy_trading.data.preprocessing import create_covariate_pipeline


class SARIMAXForecaster(IForecaster):
    """SARIMAX with lagged covariates (lag-24 by default to prevent time-travel)."""

    def __init__(
        self,
        quantity_name: str = "price",
        covariate_names: list[str] | None = None,
        freq: str = "1h",
        seasonal_period: int = 24,
        order: tuple | None = None,
        seasonal_order: tuple | None = None,
        covariate_lags: list[int] | None = None,
        scaler_type: str = "robust",
    ):
        self.quantity_name = quantity_name
        self.covariate_names = covariate_names or []
        self.freq = freq
        self.seasonal_period = seasonal_period
        self.order = order
        self.seasonal_order = seasonal_order or (1, 0, 1, seasonal_period)
        self.covariate_lags = covariate_lags or [24]
        self.scaler_type = scaler_type

        self._model: ARIMA | AutoARIMA | None = None
        self._preprocessing_pipeline = None
        self._is_fitted = False
        self._last_timestamp = None
        self._training_time: float = 0.0
        self._lagged_covariate_names: list[str] = []
        self._train_df_tail: pl.DataFrame | None = None

    @property
    def model_name(self) -> str:
        if self.order:
            return f"SARIMAX{self.order}x{self.seasonal_order}[{len(self.covariate_names)}cov]"
        return f"AutoSARIMAX[{len(self.covariate_names)}cov]"

    def fit(self, train_df: pl.DataFrame) -> None:
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")

        missing = set(self.covariate_names) - set(train_df.columns)
        if missing:
            raise ValueError(f"Missing covariate columns: {missing}")

        train_df = train_df.sort("ds")
        max_lag = max(self.covariate_lags) if self.covariate_lags else 0
        min_samples = max(self.seasonal_period * 2, max_lag * 2)
        if len(train_df) < min_samples:
            raise ValueError(f"Insufficient data: need at least {min_samples} rows, got {len(train_df)}")

        self._train_df_tail = train_df.tail(max_lag).clone()
        train_with_lags = self._create_lagged_dataframe(train_df).drop_nulls()
        self._last_timestamp = train_with_lags["ds"].max()

        if self._lagged_covariate_names:
            self._preprocessing_pipeline = create_covariate_pipeline(
                numeric_features=self._lagged_covariate_names,
                scaler_type=self.scaler_type,
                imputer_strategy="median",
            )
            X_train = train_with_lags[self._lagged_covariate_names].to_pandas()
            X_train_scaled = self._preprocessing_pipeline.fit_transform(X_train)
        else:
            X_train_scaled = None

        y_train = train_with_lags[self.quantity_name].to_numpy()

        if self.order is not None:
            self._model = ARIMA(
                order=self.order,
                season_length=self.seasonal_period,
                seasonal_order=self.seasonal_order,
            )
        else:
            self._model = AutoARIMA(season_length=self.seasonal_period)

        t0 = time.time()
        self._model = self._model.fit(y=y_train, X=X_train_scaled) if X_train_scaled is not None else self._model.fit(y=y_train)
        self._training_time = time.time() - t0
        self._is_fitted = True

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        if not self._is_fitted or self._model is None:
            raise ValueError("Call fit() before predict()")

        if self._lagged_covariate_names:
            future_cov = covariates if covariates is not None else self._create_persistence_forecast(horizon)
            X_future = self._construct_future_lags(future_cov, horizon)
            X_future_scaled = self._preprocessing_pipeline.transform(X_future)
        else:
            X_future_scaled = None

        forecast_dict = self._model.predict(h=horizon, X=X_future_scaled)
        forecast_values = forecast_dict["mean"] if isinstance(forecast_dict, dict) else forecast_dict

        future_ds = future_timestamps(self._last_timestamp, horizon, self.freq)
        forecast_df = pl.DataFrame({"ds": future_ds, self.quantity_name: forecast_values})

        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
            training_time_seconds=self._training_time,
        )

    def _create_lagged_dataframe(self, df: pl.DataFrame) -> pl.DataFrame:
        df_out = df.clone()
        self._lagged_covariate_names = []
        for covariate in self.covariate_names:
            for lag in self.covariate_lags:
                col = f"{covariate}_lag{lag}"
                df_out = df_out.with_columns(pl.col(covariate).shift(lag).alias(col))
                self._lagged_covariate_names.append(col)
        return df_out

    def _construct_future_lags(self, future_covariates_df: pl.DataFrame, horizon: int) -> pd.DataFrame:
        train_tail_covs = self._train_df_tail.select(["ds"] + self.covariate_names)
        combined = pl.concat([train_tail_covs, future_covariates_df], how="vertical")
        combined_with_lags = self._create_lagged_dataframe(combined)
        return combined_with_lags.tail(horizon)[self._lagged_covariate_names].to_pandas()

    def _create_persistence_forecast(self, horizon: int) -> pl.DataFrame:
        last_row = self._train_df_tail.tail(1)
        future_ds = future_timestamps(self._last_timestamp, horizon, self.freq)
        data: dict = {"ds": future_ds}
        for cov in self.covariate_names:
            data[cov] = [last_row[cov][0]] * horizon
        return pl.DataFrame(data)
