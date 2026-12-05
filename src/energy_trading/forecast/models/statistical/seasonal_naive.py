"""Seasonal Naive forecaster — simplest possible baseline."""

from datetime import timedelta
from itertools import cycle
from zoneinfo import ZoneInfo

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

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:  # noqa: ARG002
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


class SimilarDayNaive(IForecaster):
    """Similar-day naive benchmark from the electricity price forecasting literature.

    Monday, Saturday and Sunday take the price from the same hour one week earlier;
    Tuesday to Friday take the price from the same hour one day earlier. Weekdays are
    taken in ``timezone`` because the auction runs on local days, while ``ds`` stays
    naive UTC. When the lagged hour lies beyond the training data, the forecast for
    that hour is used instead.
    """

    LAST_WEEK_DAYS = frozenset({0, 5, 6})  # Monday, Saturday, Sunday

    def __init__(self, quantity_name: str = "price", freq: str = "1h", timezone: str = "Europe/Berlin"):
        if freq not in ("1h", "h", "hours"):
            raise ValueError("SimilarDayNaive works on hourly data")
        self.quantity_name = quantity_name
        self.freq = freq
        self.timezone = timezone
        self._history: dict = {}
        self._last_ts = None

    @property
    def model_name(self) -> str:
        return "SimilarDayNaive"

    def fit(self, train_df: pl.DataFrame) -> None:
        if len(train_df) < 168:
            raise ValueError(f"Need at least 168 rows, got {len(train_df)}")
        tail = train_df.sort("ds").select(["ds", self.quantity_name]).tail(168)
        self._history = dict(zip(tail["ds"].to_list(), tail[self.quantity_name].to_list(), strict=True))
        self._last_ts = tail["ds"].max()

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:  # noqa: ARG002
        if self._last_ts is None:
            raise ValueError("Call fit() before predict()")
        tz, utc = ZoneInfo(self.timezone), ZoneInfo("UTC")
        values = dict(self._history)
        future_ds = future_timestamps(self._last_ts, horizon, self.freq)
        forecast = []
        for ts in future_ds:
            weekday = ts.replace(tzinfo=utc).astimezone(tz).weekday()
            lag = timedelta(hours=168 if weekday in self.LAST_WEEK_DAYS else 24)
            value = values[ts - lag]
            values[ts] = value
            forecast.append(value)

        return ForecastResult(
            forecast_df=pl.DataFrame({"ds": future_ds, self.quantity_name: forecast}),
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
            training_time_seconds=0.0,
        )
