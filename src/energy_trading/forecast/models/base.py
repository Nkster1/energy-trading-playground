from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import polars as pl

from energy_trading.types import OptimizationInput, PriceTrajectory


@dataclass(frozen=True)
class ForecastResult:
    """Point forecast with optional quantile columns.

    forecast_df columns: ds, {quantity_name}[, {quantity_name}_qNN, ...]
    """

    forecast_df: pl.DataFrame
    quantity_name: str
    freq: str
    model_name: str
    training_time_seconds: float | None = None

    def get_point_forecast(self) -> pl.Series:
        return self.forecast_df[self.quantity_name]

    def to_single(self) -> OptimizationInput:
        """Point forecast → one deterministic scenario."""
        df = self.forecast_df
        ds = df["ds"].cast(pl.Datetime).to_numpy().astype("datetime64[ns]")
        prices = df[self.quantity_name].to_numpy().astype(np.float64)
        return OptimizationInput(
            trajectories=[PriceTrajectory(ds=ds, prices=prices, freq=self.freq)],
            quantity_name=self.quantity_name,
        )

    def to_quantile_scenarios(self, quantiles: list[float]) -> OptimizationInput:
        """Each quantile column → one scenario (for stochastic dispatch).

        Expects columns named {quantity_name}_qNN (e.g. price_q10, price_q90).
        """
        df = self.forecast_df
        ds = df["ds"].cast(pl.Datetime).to_numpy().astype("datetime64[ns]")
        trajectories = []
        for q in quantiles:
            col = f"{self.quantity_name}_q{int(q * 100)}"
            if col not in df.columns:
                raise ValueError(f"Quantile column '{col}' not found. Available: {df.columns}")
            prices = df[col].to_numpy().astype(np.float64)
            trajectories.append(PriceTrajectory(ds=ds, prices=prices, freq=self.freq))
        return OptimizationInput(trajectories=trajectories, quantity_name=self.quantity_name)

class IForecaster(ABC):
    """Base interface for all forecasting models.

    fit() trains on a Polars DataFrame with columns ds + target.
    predict() returns a ForecastResult.
    Models that require covariates raise ValueError when covariates=None.
    """

    @abstractmethod
    def fit(self, train_df: pl.DataFrame) -> None: ...

    @abstractmethod
    def predict(
        self,
        horizon: int,
        covariates: pl.DataFrame | None = None,
    ) -> ForecastResult: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...
