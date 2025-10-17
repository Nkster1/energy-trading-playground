"""
Seasonal Naive Forecaster - Simplest Baseline.

This model implements the most basic seasonal forecasting strategy:
    forecast[t+k] = actual[t+k-seasonal_period]

For day-ahead electricity price forecasting with hourly data:
    forecast[tomorrow at 14:00] = actual[today at 14:00]

This is the MINIMUM VIABLE BASELINE. Any sophisticated model must beat
this to be considered useful.

Key Properties:
- Zero training time (just stores last seasonal_period values)
- Deterministic (no probabilistic forecasts)
- Perfect for debugging and sanity checks
- Surprisingly strong baseline for electricity prices (captures daily
  patterns)

Example:
    >>> forecaster = SeasonalNaive(
    ...     quantity_name="price",
    ...     seasonal_period=24  # 24 hours
    ... )
    >>> forecaster.fit(train_df)
    >>> result = forecaster.predict(horizon=24)  # Next day
"""

from itertools import cycle

import polars as pl

from energy_trading.forecast.models.base import ForecastResult, IForecaster


class SeasonalNaive(IForecaster):
    """
    Seasonal Naive forecaster - simplest possible baseline.

    Strategy: forecast[t] = actual[t - seasonal_period]

    This refactored version allows forecasting beyond a single seasonal
    period by repeating the cycle of the last known season.

    Args:
        quantity_name: Name of the target column (e.g., "price")
        seasonal_period: Seasonal lag (e.g., 24 for daily pattern in
                         hourly data)
        freq: Frequency string (e.g., "1h")

    Example:
        >>> forecaster = SeasonalNaive(
        ...     quantity_name="price",
        ...     seasonal_period=24,
        ...     freq="1h"
        ... )
        >>> forecaster.fit(train_df)
        >>> result = forecaster.predict(horizon=48) # Forecast 2 days
        >>> print(f"Forecast: {result.get_point_forecast()}")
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
        """Model name for logging."""
        return f"SeasonalNaive(period={self.seasonal_period})"

    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Store last seasonal_period values for forecasting.

        Args:
            train_df: Training data with columns:
                - ds: datetime
                - {quantity_name}: target variable

        Raises:
            ValueError: If required columns missing or insufficient data
        """
        # Validate input
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")

        if len(train_df) < self.seasonal_period:
            raise ValueError(f"Insufficient data: need at least {self.seasonal_period} rows, got {len(train_df)}")

        # Sort by timestamp to ensure correctness
        train_df = train_df.sort("ds")

        # Store last seasonal_period values
        self._last_values = train_df.select(["ds", self.quantity_name]).tail(self.seasonal_period)

        self._is_fitted = True

    def predict(self, horizon: int) -> ForecastResult:
        """
        Generate seasonal naive forecast.

        This can forecast multiple seasons ahead by repeating the last
        known seasonal cycle.

        Args:
            horizon: Number of timesteps to forecast

        Returns:
            ForecastResult: Point forecast only (no quantiles)

        Raises:
            ValueError: If not fitted.
        """
        if not self._is_fitted or self._last_values is None:
            raise ValueError("Model not fitted. Call fit() before predict().")

        # Get last timestamp from the training data
        last_timestamp = self._last_values["ds"].max()

        # Parse frequency to timedelta
        freq_mapping = {
            "1h": "1h",
            "1d": "1d",
            "hours": "1h",
            "days": "1d",
            "h": "1h",
            "d": "1d",
        }
        interval = freq_mapping.get(self.freq, self.freq)

        # Generate future timestamps by manually creating them
        # This avoids issues with pl.duration and pl.datetime_range
        import datetime as dt

        # Determine timedelta from freq
        if interval == "1h" or self.freq == "hours":
            delta = dt.timedelta(hours=1)
        elif interval == "1d" or self.freq == "days":
            delta = dt.timedelta(days=1)
        else:
            # Try to parse as Polars duration string (e.g., "1h", "2d")
            delta = dt.timedelta(hours=1)  # Default to hourly

        future_dates = [last_timestamp + delta * (i + 1) for i in range(horizon)]

        # Create forecast by cycling through the last seasonal_period
        # values. This allows the horizon to be greater than the
        # seasonal period.
        forecast_values_iterator = cycle(self._last_values[self.quantity_name].to_list())
        forecast_values = [next(forecast_values_iterator) for _ in range(horizon)]

        # Build forecast dataframe
        forecast_df = pl.DataFrame({
            "ds": future_dates,
            self.quantity_name: forecast_values,
        })

        return ForecastResult(
            forecast_df=forecast_df,
            quantity_name=self.quantity_name,
            freq=self.freq,
            model_name=self.model_name,
            training_time_seconds=0.0,  # No training needed
            training_samples=len(self._last_values),
        )

    def __repr__(self) -> str:
        """String representation."""
        fitted_status = "fitted" if self._is_fitted else "not fitted"
        return (
            f"SeasonalNaive("
            f"quantity_name='{self.quantity_name}', "
            f"seasonal_period={self.seasonal_period}, "
            f"freq='{self.freq}', "
            f"status='{fitted_status}')"
        )
