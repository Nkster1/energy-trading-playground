"""MSTL (Multiple Seasonal-Trend decomposition using LOESS) forecaster."""

import time

import polars as pl
from statsforecast.models import MSTL as StatsForecastMSTL
from statsforecast.models import AutoARIMA

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.utils import future_timestamps


class MSTLForecaster(IForecaster):
    """MSTL forecaster with daily + weekly seasonality decomposition."""

    def __init__(
        self,
        quantity_name: str = "price",
        season_lengths: list[int] | None = None,
        freq: str = "1h",
        trend_forecaster=None,
    ):
        self.quantity_name = quantity_name
        self.season_lengths = season_lengths or [24, 168]
        self.freq = freq
        self.trend_forecaster = trend_forecaster or AutoARIMA(season_length=1)
        self._model: StatsForecastMSTL | None = None
        self._is_fitted = False
        self._last_timestamp = None
        self._training_time: float = 0.0

    @property
    def model_name(self) -> str:
        return f"MSTL(seasons={'+'.join(map(str, self.season_lengths))})"

    def fit(self, train_df: pl.DataFrame) -> None:
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")

        min_samples = max(self.season_lengths) * 2
        if len(train_df) < min_samples:
            raise ValueError(f"Need at least {min_samples} rows, got {len(train_df)}")

        train_df = train_df.sort("ds")
        self._last_timestamp = train_df["ds"].max()

        model = StatsForecastMSTL(
            season_length=self.season_lengths,
            trend_forecaster=self.trend_forecaster,
        )
        y = train_df[self.quantity_name].to_numpy()

        t0 = time.time()
        self._model = model.fit(y=y)
        self._training_time = time.time() - t0
        self._is_fitted = True

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        if not self._is_fitted or self._model is None:
            raise ValueError("Call fit() before predict()")

        forecast_dict = self._model.predict(h=horizon)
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
