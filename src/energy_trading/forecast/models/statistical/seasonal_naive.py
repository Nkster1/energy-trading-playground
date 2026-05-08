"""Seasonal Naive forecaster — simplest possible baseline."""

from itertools import cycle

import polars as pl

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.utils import future_timestamps


class SeasonalNaive(IForecaster):
    """Forecast: value at t = value at t - seasonal_period.

    Cycles the last known season for horizons longer than seasonal_period.
    """

    def __init__(
        self,
        quantity_name: str = "price",
        seasonal_period: int = 24,
        freq: str = "1h",
    ):
        self.quantity_name = quantity_name
        self.seasonal_period = seasonal_period
        self.freq = freq
        self._last_values: pl.DataFrame | None = None
        self._is_fitted = False

    @property
    def model_name(self) -> str:
        return f"SeasonalNaive(period={self.seasonal_period})"

    def fit(self, train_df: pl.DataFrame) -> None:
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")
        if len(train_df) < self.seasonal_period:
            raise ValueError(f"Need at least {self.seasonal_period} rows, got {len(train_df)}")

        self._last_values = train_df.sort("ds").select(["ds", self.quantity_name]).tail(self.seasonal_period)
        self._is_fitted = True

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        if not self._is_fitted or self._last_values is None:
            raise ValueError("Call fit() before predict()")

        last_ts = self._last_values["ds"].max()
        future_ds = future_timestamps(last_ts, horizon, self.freq)

        values_iter = cycle(self._last_values[self.quantity_name].to_list())
        forecast_values = [next(values_iter) for _ in range(horizon)]

        forecast_df = pl.DataFrame({"ds": future_ds, self.quantity_name: forecast_values})
        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
            training_time_seconds=0.0,
        )
