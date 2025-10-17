"""
MSTL (Multiple Seasonal-Trend decomposition using LOESS) Forecaster.

MSTL is a univariate time series model that handles multiple seasonal
patterns simultaneously. Perfect for electricity prices with:
- Daily seasonality (24-hour cycle)
- Weekly seasonality (168-hour cycle)

Key Features:
- No exogenous variables needed (pure time series)
- Automatic decomposition: Trend + Seasonalities + Remainder
- Robust to outliers and missing data
- Fast training and prediction

Reference:
    Bandara et al. (2021). "MSTL: A Seasonal-Trend Decomposition
    Algorithm for Time Series with Multiple Seasonal Patterns"
"""

from typing import Optional, List
import time

import polars as pl
import pandas as pd
from statsforecast.models import MSTL as StatsForecastMSTL
from statsforecast.models import AutoARIMA

from energy_trading.forecast.models.base import ForecastResult, IForecaster


class MSTLForecaster(IForecaster):
    """
    MSTL forecaster for electricity price prediction.

    Uses Multiple Seasonal-Trend decomposition with LOESS to model
    complex seasonal patterns. Decomposes the time series into:
    - Trend component
    - Multiple seasonal components (e.g., daily + weekly)
    - Remainder (residuals)

    Then forecasts each component separately and recombines.

    Args:
        quantity_name: Name of target variable (e.g., "price")
        season_lengths: List of seasonal periods
                        Default: [24, 168] for hourly data (daily +
                        weekly)
        freq: Frequency string (e.g., "1h")
        trend_forecaster: Model for trend component
                          Default: AutoARIMA()

    Example:
        >>> forecaster = MSTLForecaster(
        ...     quantity_name="price",
        ...     season_lengths=[24, 168],
        ...     freq="1h"
        ... )
        >>> forecaster.fit(train_df)
        >>> result = forecaster.predict(horizon=24)
        >>> print(f"Forecast: {result.get_point_forecast()}")
    """

    def __init__(
        self,
        quantity_name: str = "price",
        season_lengths: List[int] = None,
        freq: str = "1h",
        trend_forecaster=None,
    ):
        self.quantity_name = quantity_name
        self.season_lengths = season_lengths or [24, 168]
        self.freq = freq

        # Default trend forecaster
        if trend_forecaster is None:
            trend_forecaster = AutoARIMA(season_length=1)

        self.trend_forecaster = trend_forecaster
        self._model: Optional[StatsForecastMSTL] = None
        self._is_fitted = False
        self._last_timestamp: Optional[pl.Datetime] = None
        self._training_samples: int = 0

    @property
    def model_name(self) -> str:
        """Model name for logging."""
        season_str = "+".join(map(str, self.season_lengths))
        return f"MSTL(seasons={season_str})"

    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Train MSTL model on historical data.

        Args:
            train_df: Training data with columns:
                - ds: datetime (timestamp)
                - {quantity_name}: target variable

        Raises:
            ValueError: If required columns missing or insufficient data
        """
        # Validate input
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")

        # Check sufficient data
        min_samples = max(self.season_lengths) * 2
        if len(train_df) < min_samples:
            raise ValueError(f"Insufficient data: need at least {min_samples} rows, got {len(train_df)}")

        # Sort by timestamp
        train_df = train_df.sort("ds")

        # Store metadata
        self._last_timestamp = train_df["ds"].max()
        self._training_samples = len(train_df)

        # Create MSTL model
        self._model = StatsForecastMSTL(
            season_length=self.season_lengths,
            trend_forecaster=self.trend_forecaster,
        )

        # Extract target series
        y = train_df[self.quantity_name].to_numpy()

        # Fit model (statsforecast uses fit directly on array)
        start_time = time.time()
        self._model = self._model.fit(y=y)
        self._training_time = time.time() - start_time

        self._is_fitted = True

    def predict(self, horizon: int) -> ForecastResult:
        """
        Generate MSTL forecast.

        Args:
            horizon: Number of timesteps to forecast

        Returns:
            ForecastResult: Point forecast only (MSTL doesn't produce
            quantiles)

        Raises:
            ValueError: If not fitted
        """
        if not self._is_fitted or self._model is None:
            raise ValueError("Model not fitted. Call fit() before predict().")

        if self._last_timestamp is None:
            raise ValueError("No training data timestamp available")

        # Generate forecast using statsforecast
        forecast_dict = self._model.predict(h=horizon)

        # Extract forecast values (statsforecast returns dict)
        if isinstance(forecast_dict, dict) and "mean" in forecast_dict:
            forecast_values = forecast_dict["mean"]
        else:
            # If direct array returned
            forecast_values = forecast_dict

        # Generate future timestamps
        future_dates = self._generate_future_dates(horizon)

        # Build forecast dataframe
        forecast_df = pl.DataFrame({"ds": future_dates, self.quantity_name: forecast_values})

        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
            training_time_seconds=self._training_time,
            training_samples=self._training_samples,
        )

    def _generate_future_dates(self, horizon: int) -> List:
        """
        Generate future timestamp list.

        Uses manual generation with python datetime due to polars
        date_range limitations with sub-day intervals.
        """
        import datetime as dt

        # Parse frequency to timedelta
        if self.freq in ["1h", "h", "hours"]:
            delta = dt.timedelta(hours=1)
        elif self.freq in ["1d", "d", "days"]:
            delta = dt.timedelta(days=1)
        else:
            # Try to handle other formats
            raise ValueError(f"Unsupported frequency: {self.freq}. Use '1h', 'hours', '1d', or 'days'")

        # Generate future dates
        future_dates = [self._last_timestamp + delta * (i + 1) for i in range(horizon)]

        return future_dates

    def __repr__(self) -> str:
        """String representation."""
        fitted_status = "fitted" if self._is_fitted else "not fitted"
        season_str = "+".join(map(str, self.season_lengths))
        return (
            f"MSTLForecaster("
            f"quantity_name='{self.quantity_name}', "
            f"season_lengths=[{season_str}], "
            f"freq='{self.freq}', "
            f"status='{fitted_status}')"
        )
