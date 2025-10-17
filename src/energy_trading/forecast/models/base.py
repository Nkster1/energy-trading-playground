"""
Base interface for all forecasting models.

This module defines the core abstractions that ALL forecasters must
implement, ensuring consistency and composability across the framework.

Key Design Principles:
- Simple interface: fit() and predict()
- Returns rich ForecastResult (supports probabilistic forecasts)
- Converts to OptimizationInputTrajectory for optimization
- Framework-agnostic (works with statsforecast, mlforecast, sklearn,
  pytorch, etc.)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import polars as pl

from energy_trading.data.optimization_input_trajectory import (
    OptimizationInputTrajectory,
)


@dataclass(frozen=True)
class ForecastResult:
    """
    Rich forecast result supporting both point and probabilistic
    forecasts.

    This is the INTERNAL representation used by forecasters. It supports:
    - Point forecasts (median/mean)
    - Quantile forecasts (e.g., 10th, 50th, 90th percentiles)
    - Sample-based forecasts (e.g., 100 scenarios)
    - Metadata (model name, training time, etc.)

    For optimization, convert to OptimizationInputTrajectory via
    .to_optimization_input().
    """

    forecast_df: pl.DataFrame
    # Must have columns: ds, {quantity_name}
    # Optional columns: {quantity_name}_q10, {quantity_name}_q50,
    # {quantity_name}_q90, etc.

    quantity_name: str  # e.g., "price"
    freq: str  # e.g., "1h"
    model_name: str  # e.g., "SeasonalNaive"

    # Optional metadata
    training_time_seconds: float | None = None
    training_samples: int | None = None

    def to_optimization_input(self, quantile: float | None = None) -> OptimizationInputTrajectory:
        """
        Convert to OptimizationInputTrajectory for optimization.

        Args:
            quantile: Which quantile to use (e.g., 0.5 for median).
                     If None, uses the point forecast column.

        Returns:
            OptimizationInputTrajectory: Single deterministic trajectory
        """
        df = self.forecast_df.clone()

        if quantile is not None:
            # Use quantile forecast
            quantile_col = f"{self.quantity_name}_q{int(quantile * 100)}"
            if quantile_col not in df.columns:
                raise ValueError(f"Quantile column {quantile_col} not found. Available columns: {df.columns}")
            # Rename quantile column to quantity_name
            df = df.rename({quantile_col: self.quantity_name})

        # Select only required columns
        df = df.select(["ds", self.quantity_name])

        return OptimizationInputTrajectory(
            forecast_df=df,
            freq=self.freq,
            quantity_name=self.quantity_name,
        )

    def get_point_forecast(self) -> pl.Series:
        """
        Get the point forecast as a polars Series.

        Returns:
            pl.Series: Point forecast values
        """
        return self.forecast_df[self.quantity_name]

    def get_quantile_forecast(self, quantile: float) -> pl.Series:
        """
        Get a specific quantile forecast.

        Args:
            quantile: Quantile to retrieve (e.g., 0.5 for median)

        Returns:
            pl.Series: Quantile forecast values
        """
        quantile_col = f"{self.quantity_name}_q{int(quantile * 100)}"
        if quantile_col not in self.forecast_df.columns:
            raise ValueError(f"Quantile column {quantile_col} not found. Available columns: {self.forecast_df.columns}")
        return self.forecast_df[quantile_col]


class IForecaster(ABC):
    """
    Base interface for all forecasting models.

    All forecasters must implement fit() and predict() methods.
    This ensures consistency across statistical models (SARIMA, MSTL),
    ML models (XGBoost, LightGBM), and deep learning models (LSTM, etc.).

    Example:
        >>> forecaster = SeasonalNaive(seasonal_period=24)
        >>> forecaster.fit(train_df)
        >>> result = forecaster.predict(horizon=24)
        >>> opt_input = result.to_optimization_input()
    """

    @abstractmethod
    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Train the forecaster on historical data.

        Args:
            train_df: Training data with columns:
                - ds: datetime (timestamp)
                - {quantity_name}: target variable (e.g., "price")
                - Optional: exogenous variables (e.g., "demand",
                  "solar_generation")

        Notes:
            - The forecaster should store any necessary state internally
            - Calling fit() multiple times should retrain from scratch
            - The quantity_name is typically set in __init__
        """
        pass

    @abstractmethod
    def predict(self, horizon: int) -> ForecastResult:
        """
        Generate forecast for the next `horizon` timesteps.

        Args:
            horizon: Number of timesteps to forecast

        Returns:
            ForecastResult: Rich forecast with point and/or quantile
            predictions

        Notes:
            - Must call fit() before predict()
            - Returns ForecastResult (not OptimizationInputTrajectory)
            - For optimization, call .to_optimization_input() on result
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Human-readable model name for logging and identification.

        Returns:
            str: Model name (e.g., "SeasonalNaive", "MSTL",
            "XGBoost+MSTL")
        """
        pass


class IForecasterWithCovariates(IForecaster):
    """
    Extended interface for forecasters that use exogenous variables.

    Some forecasters (e.g., XGBoost, SARIMAX) can use external covariates
    like demand, solar generation, etc. to improve predictions.

    CRITICAL: To prevent time-travel, future covariates must be
    FORECASTED, not actual values!

    Example:
        >>> forecaster = XGBoostForecaster(
        ...     quantity_name="price",
        ...     covariate_names=["demand", "solar_generation"]
        ... )
        >>> forecaster.fit(train_df)
        >>> # WRONG: using actual future covariates (time-travel!)
        >>> # result = forecaster.predict(horizon=24,
        ...                               future_covariates_df=actuals)
        >>> # RIGHT: using forecasted future covariates
        >>> result = forecaster.predict(
        ...     horizon=24,
        ...     future_covariates_df=forecasted_covariates
        ... )
    """

    @abstractmethod
    def predict(
        self,
        horizon: int,
        future_covariates_df: pl.DataFrame | None = None,
    ) -> ForecastResult:
        """
        Generate forecast using future covariate values.

        Args:
            horizon: Number of timesteps to forecast
            future_covariates_df: Future covariate values
                                  (MUST be forecasted, not actuals!)
                Must have columns:
                - ds: datetime (future timestamps)
                - {covariate_name}: forecasted values

        Returns:
            ForecastResult: Rich forecast result

        Raises:
            ValueError: If future_covariates_df is required but not
                        provided

        Notes:
            - CRITICAL: future_covariates_df must contain FORECASTED
              values, not actuals! Using actual future values causes
              time-travel bias.
            - See CovariateForecaster for generating forecasted
              covariates
        """
        pass
