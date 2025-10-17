"""
SARIMAX (Seasonal AutoRegressive Integrated Moving Average with
eXogenous variables) Forecaster.

SARIMAX extends ARIMA with:
1. Seasonal components (handles daily/weekly patterns)
2. Exogenous variables (renewable generation, demand, etc.)

Key Features:
- Supports exogenous covariates (gen_solar, gen_wind, demand)
- Automatic covariate scaling via sklearn pipelines
- Seasonal patterns (24h daily cycle)
- Phase 2: Uses lagged covariates to prevent time-travel
- Automatic future covariate matrix construction

Reference:
    Box, Jenkins, Reinsel (2015). "Time Series Analysis: Forecasting
    and Control"
"""

from typing import Optional, List
import time

import polars as pl
import pandas as pd
import numpy as np
from statsforecast.models import AutoARIMA, ARIMA

from energy_trading.forecast.models.base import (
    ForecastResult,
    IForecasterWithCovariates,
)
from energy_trading.data.preprocessing import create_covariate_pipeline


class SARIMAXForecaster(IForecasterWithCovariates):
    """
    SARIMAX forecaster with exogenous variables for electricity prices.

    Combines seasonal ARIMA modeling with external predictors like:
    - Renewable generation (solar, wind)
    - Demand/load
    - Time features

    **CRITICAL**: In Phase 2, uses LAGGED covariates to prevent
    time-travel.
    The forecaster automatically constructs the lagged feature matrix
    for prediction.

    Args:
        quantity_name: Target variable name (e.g., "price")
        covariate_names: List of exogenous variable names
        freq: Frequency string (e.g., "1h")
        seasonal_period: Seasonal period (default: 24 for daily pattern)
        order: ARIMA order (p, d, q). If None, uses AutoARIMA
        seasonal_order: Seasonal ARIMA order (P, D, Q, s).
                        If None, uses (1, 0, 1, seasonal_period)
        covariate_lags: Lag periods for covariates (Phase 2 time-travel
                        prevention).
                        Default: [24] (use yesterday's values)
        scaler_type: Scaler for covariates ('standard', 'robust')

    Example:
        >>> forecaster = SARIMAXForecaster(
        ...     quantity_name="price",
        ...     covariate_names=["gen_solar", "gen_wind_onshore",
        ...                      "demand"],
        ...     freq="1h"
        ... )
        >>> forecaster.fit(train_df)
        >>> # Forecaster automatically creates lagged covariate matrix
        >>> result = forecaster.predict(horizon=24)
    """

    def __init__(
        self,
        quantity_name: str = "price",
        covariate_names: Optional[List[str]] = None,
        freq: str = "1h",
        seasonal_period: int = 24,
        order: Optional[tuple] = None,
        seasonal_order: Optional[tuple] = None,
        covariate_lags: Optional[List[int]] = None,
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

        self._model: Optional[ARIMA] = None
        self._preprocessing_pipeline = None
        self._is_fitted = False
        self._last_timestamp: Optional[pl.Datetime] = None
        self._training_samples: int = 0
        self._training_time: float = 0.0
        self._lagged_covariate_names: List[str] = []
        self._train_df_tail: Optional[pl.DataFrame] = None

    @property
    def model_name(self) -> str:
        """Model name for logging."""
        if self.order:
            return f"SARIMAX{self.order}x{self.seasonal_order}[{len(self.covariate_names)}cov]"
        else:
            return f"AutoSARIMAX[{len(self.covariate_names)}cov]"

    def fit(self, train_df: pl.DataFrame) -> None:
        """
        Train SARIMAX model on historical data.

        Phase 2 Implementation:
        - Creates lagged features from covariates to prevent time-travel
        - Stores tail of training data for future lag construction
        - Fits preprocessing pipeline on training data
        - Trains SARIMAX model with scaled covariates

        Args:
            train_df: Training data with columns:
                - ds: datetime (timestamp)
                - {quantity_name}: target variable
                - {covariate_names}: exogenous variables

        Raises:
            ValueError: If required columns missing or insufficient data
        """
        # Validate input
        if "ds" not in train_df.columns:
            raise ValueError("train_df must have 'ds' column")
        if self.quantity_name not in train_df.columns:
            raise ValueError(f"train_df must have '{self.quantity_name}' column")

        missing_covs = set(self.covariate_names) - set(train_df.columns)
        if missing_covs:
            raise ValueError(f"Missing covariate columns: {missing_covs}")

        # Sort by timestamp
        train_df = train_df.sort("ds")

        # Check sufficient data
        max_lag = max(self.covariate_lags) if self.covariate_lags else 0
        min_samples = max(self.seasonal_period * 2, max_lag * 2)
        if len(train_df) < min_samples:
            raise ValueError(f"Insufficient data: need at least {min_samples} rows, got {len(train_df)}")

        # Store tail for future lag construction
        # Need last max_lag rows to create lags for prediction
        self._train_df_tail = train_df.tail(max_lag).clone()

        # Create lagged features for covariates (Phase 2)
        train_with_lags = self._create_lagged_dataframe(train_df, create_future_rows=False)

        # Drop rows with NaN from lagging
        train_with_lags = train_with_lags.drop_nulls()

        # Store metadata
        self._last_timestamp = train_with_lags["ds"].max()
        self._training_samples = len(train_with_lags)

        # Create preprocessing pipeline for lagged covariates
        if self._lagged_covariate_names:
            self._preprocessing_pipeline = create_covariate_pipeline(
                numeric_features=self._lagged_covariate_names,
                scaler_type=self.scaler_type,
                imputer_strategy="median",
            )

            # Fit pipeline and transform covariates
            X_train = train_with_lags[self._lagged_covariate_names].to_pandas()
            X_train_scaled = self._preprocessing_pipeline.fit_transform(X_train)
        else:
            X_train_scaled = None

        # Extract target series
        y_train = train_with_lags[self.quantity_name].to_numpy()

        # Create SARIMAX model
        if self.order is not None:
            # Use ARIMA with fixed order (clear intent)
            self._model = ARIMA(
                order=self.order,
                season_length=self.seasonal_period,
                seasonal_order=self.seasonal_order,
            )
        else:
            # Use AutoARIMA for automatic order selection
            self._model = AutoARIMA(season_length=self.seasonal_period)

        # Fit model
        start_time = time.time()
        if X_train_scaled is not None:
            self._model = self._model.fit(y=y_train, X=X_train_scaled)
        else:
            self._model = self._model.fit(y=y_train)
        self._training_time = time.time() - start_time

        self._is_fitted = True

    def predict(
        self,
        horizon: int,
        future_covariates_df: Optional[pl.DataFrame] = None,
    ) -> ForecastResult:
        """
        Generate SARIMAX forecast.

        Phase 2 Implementation:
        - Automatically constructs lagged covariate matrix for forecast
        - Appends placeholder future rows to training tail
        - Applies same lag logic as in fit()
        - Scales covariates using fitted pipeline

        Args:
            horizon: Number of timesteps to forecast
            future_covariates_df: Optional dataframe with future covariate
                                  values (non-lagged).
                                  If None, uses persistence (last known
                                  values repeat)

        Returns:
            ForecastResult: Point forecast

        Raises:
            ValueError: If not fitted
        """
        if not self._is_fitted or self._model is None:
            raise ValueError("Model not fitted. Call fit() before predict().")

        if self._last_timestamp is None:
            raise ValueError("No training data timestamp available")

        if self._train_df_tail is None:
            raise ValueError("Training tail not stored")

        # Prepare exogenous variables for forecast
        if self._lagged_covariate_names:
            # Create future covariate dataframe
            if future_covariates_df is None:
                # Use persistence: repeat last known values
                future_covariates_df = self._create_persistence_forecast(horizon)

            # Construct lagged feature matrix
            X_future = self._construct_future_lags(future_covariates_df, horizon)

            # Scale covariates
            X_future_scaled = self._preprocessing_pipeline.transform(X_future)
        else:
            X_future_scaled = None

        # Generate forecast
        forecast_dict = self._model.predict(h=horizon, X=X_future_scaled)

        # Extract forecast values
        if isinstance(forecast_dict, dict) and "mean" in forecast_dict:
            forecast_values = forecast_dict["mean"]
        else:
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

    def _create_lagged_dataframe(self, df: pl.DataFrame, create_future_rows: bool = False) -> pl.DataFrame:
        """
        Create dataframe with lagged covariate features.

        Args:
            df: Input dataframe with covariate columns
            create_future_rows: If True, includes future placeholder rows

        Returns:
            Dataframe with lagged features added
        """
        df_out = df.clone()
        self._lagged_covariate_names = []

        for covariate in self.covariate_names:
            for lag in self.covariate_lags:
                lag_col = f"{covariate}_lag{lag}"
                df_out = df_out.with_columns(pl.col(covariate).shift(lag).alias(lag_col))
                self._lagged_covariate_names.append(lag_col)

        return df_out

    def _construct_future_lags(self, future_covariates_df: pl.DataFrame, horizon: int) -> pd.DataFrame:
        """
        Construct lagged feature matrix for future predictions.

        This is the key method that prevents time-travel:
        - Concatenates training tail + future covariates
        - Applies lag transformations
        - Extracts only the future horizon rows

        Args:
            future_covariates_df: Future covariate values (non-lagged)
            horizon: Forecast horizon

        Returns:
            Pandas DataFrame with lagged features for forecast period
        """
        # Concatenate training tail with future data
        # Select only ds + covariate columns to match future_covariates_df
        train_tail_covs = self._train_df_tail.select(["ds"] + self.covariate_names)
        combined_df = pl.concat([train_tail_covs, future_covariates_df], how="vertical")

        # Apply lagging
        combined_with_lags = self._create_lagged_dataframe(combined_df, create_future_rows=True)

        # Extract only the future rows (last `horizon` rows)
        future_lags = combined_with_lags.tail(horizon)

        # Return lagged features only
        return future_lags[self._lagged_covariate_names].to_pandas()

    def _create_persistence_forecast(self, horizon: int) -> pl.DataFrame:
        """
        Create naive persistence forecast for covariates.

        Simply repeats the last known value for each covariate.

        Args:
            horizon: Forecast horizon

        Returns:
            DataFrame with repeated covariate values
        """
        # Get last row of training tail
        last_row = self._train_df_tail.tail(1)

        # Generate future timestamps
        future_dates = self._generate_future_dates(horizon)

        # Create repeated values
        persistence_data = {"ds": future_dates}

        for covariate in self.covariate_names:
            last_value = last_row[covariate][0]
            persistence_data[covariate] = [last_value] * horizon

        return pl.DataFrame(persistence_data)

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
        return (
            f"SARIMAXForecaster("
            f"quantity_name='{self.quantity_name}', "
            f"covariates={len(self.covariate_names)}, "
            f"seasonal_period={self.seasonal_period}, "
            f"freq='{self.freq}', "
            f"status='{fitted_status}')"
        )
