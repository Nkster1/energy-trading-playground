"""
MLForecast-based XGBoost forecaster with Direct Multi-Step strategy.

This is the CORRECT approach for multi-horizon forecasting:
- Uses MLForecast library to handle ALL feature engineering
- Trains H separate models (one per horizon) automatically
- No manual implementation of lags/rolling features/temporal features needed
- Prevents data leakage and error accumulation

MLForecast handles:
1. Automatic lag feature creation
2. Rolling statistics (mean, std, etc.)
3. Date/time features
4. Direct multi-step training (H models)
5. Proper handling of exogenous variables

This replaces the buggy custom implementation!
"""

from typing import Any

import pandas as pd
import polars as pl
import xgboost as xgb
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

from energy_trading.forecast.models.base import ForecastResult, IForecasterWithCovariates


class MLForecastXGBoost(IForecasterWithCovariates):
    """
    MLForecast-based Direct Multi-Step XGBoost forecaster.

    This forecaster:
    - Trains H separate XGBoost models (one per forecast horizon)
    - Uses MLForecast for automatic feature engineering
    - Supports exogenous variables (covariates)
    - Prevents data leakage through proper Direct Multi-Step strategy

    Example:
        >>> forecaster = MLForecastXGBoost(
        ...     quantity_name="price",
        ...     max_horizon=24,
        ...     freq="1h",
        ...     lags=[1, 2, 3, 24, 168],
        ...     covariate_names=["demand", "gen_wind"]
        ... )
        >>> forecaster.fit(train_df)
        >>> result = forecaster.predict(horizon=24)

    Args:
        quantity_name: Name of target variable (e.g., "price")
        max_horizon: Maximum forecast horizon  (H)
        freq: Time frequency (e.g., "1h", "1d")
        lags: List of lag periods for target variable
        covariate_names: List of exogenous covariate names
        xgb_params: XGBoost model parameters
        rolling_windows: Window sizes for rolling features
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
    ):
        self.quantity_name = quantity_name
        self.max_horizon = max_horizon
        self.freq = freq
        self.lags = lags or [1, 2, 3, 24, 168]
        self.covariate_names = covariate_names or []
        self.rolling_windows = rolling_windows or [24, 168]

        # XGBoost parameters
        default_params = {
            "objective": "reg:squarederror",
            "max_depth": 5,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }
        if xgb_params:
            default_params.update(xgb_params)
        self.xgb_params = default_params

        # Create XGBoost model
        self.model = xgb.XGBRegressor(**self.xgb_params)

        # Create lag transforms (rolling statistics)
        # Apply rolling features on first lag (t-1)
        self.lag_transforms = {
            1: [RollingMean(window_size=w) for w in self.rolling_windows]
            + [RollingStd(window_size=w) for w in self.rolling_windows]
        }

        # Date features (temporal)
        self.date_features = ["hour", "dayofweek", "dayofyear", "month", "quarter"]

        # Initialize MLForecast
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
        """Return model identifier."""
        return f"MLForecast-XGBoost(H={self.max_horizon})"

    def _prepare_data(self, df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
        """
        Convert input data to MLForecast format.

        MLForecast requires:
        - unique_id: Series identifier
        - ds: Datetime column
        - y: Target variable
        - Additional columns: Exogenous variables
        """
        # Convert Polars to Pandas if needed
        if isinstance(df, pl.DataFrame):
            df = df.to_pandas()

        # Rename columns for MLForecast
        df_mlf = df.copy()

        # Assume first datetime column is 'ds' if not already named
        if "ds" not in df_mlf.columns:
            datetime_cols = df_mlf.select_dtypes(include=["datetime64"]).columns
            if len(datetime_cols) > 0:
                df_mlf = df_mlf.rename(columns={datetime_cols[0]: "ds"})
            else:
                msg = "DataFrame must have a datetime column"
                raise ValueError(msg)

        # Rename target to 'y'
        if self.quantity_name != "y":
            df_mlf = df_mlf.rename(columns={self.quantity_name: "y"})

        # Add unique_id (MLForecast requires this)
        df_mlf["unique_id"] = "series_01"

        # Select required columns
        cols = ["unique_id", "ds", "y"] + self.covariate_names
        return df_mlf[cols]

    def fit(self, train_df: pd.DataFrame | pl.DataFrame) -> None:
        """
        Fit H XGBoost models using Direct Multi-Step strategy.

        MLForecast automatically:
        1. Creates lag features from target
        2. Creates rolling features
        3. Creates date features
        4. Creates H training datasets (one per horizon)
        5. Trains H separate models

        Args:
            train_df: Training data with columns:
                - ds (or datetime column): timestamps
                - {quantity_name}: target variable
                - Optional: covariate columns
        """
        # Prepare data (exogenous variables should already be in the DataFrame)
        processed_df = self._prepare_data(train_df)

        print(f"\n{'=' * 60}")
        print("Training MLForecast XGBoost Forecaster")
        print(f"{'=' * 60}")
        print(f"Strategy: Direct Multi-Step (H={self.max_horizon} models)")
        print(f"Lags: {self.lags}")
        print(f"Rolling windows: {self.rolling_windows}")
        print(f"Covariates: {self.covariate_names}")
        print(f"Training samples: {len(processed_df):,}")

        # Fit MLForecast with Direct Multi-Step
        # Note: Exogenous variables are passed within the dataframe itself
        self.forecaster.fit(
            processed_df,
            max_horizon=self.max_horizon,
            static_features=[],  # This enables Direct Multi-Step!
        )

        self.is_fitted = True
        print(f"\n✅ Training complete!")
        print(f"{'=' * 60}\n")

    def predict(self, horizon: int, future_covariates_df: pd.DataFrame | pl.DataFrame | None = None) -> ForecastResult:
        """
        Generate multi-step ahead forecast using Direct Multi-Step models.

        Each horizon uses its dedicated model (no recursion!).

        Args:
            horizon: Number of steps to forecast (must be <= max_horizon)
            future_covariates_df: Future covariate values (optional)
                Must have columns:
                - ds (or datetime): timestamps
                - {covariate_name}: covariate values

        Returns:
            ForecastResult with forecast DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Must call fit() before predict()")

        if horizon > self.max_horizon:
            msg = (
                f"Requested horizon {horizon} exceeds max_horizon {self.max_horizon}. Retrain with larger max_horizon."
            )
            raise ValueError(msg)

        # Prepare future exogenous variables
        X_future = None
        if self.covariate_names:
            if future_covariates_df is None:
                msg = f"Model requires future covariates: {self.covariate_names}. Must provide forecasted values."
                raise ValueError(msg)

            # Convert to pandas if needed
            if isinstance(future_covariates_df, pl.DataFrame):
                future_covariates_df = future_covariates_df.to_pandas()

            # Prepare X_future
            X_future = future_covariates_df.copy()

            # Rename datetime column if needed
            if "ds" not in X_future.columns:
                datetime_cols = X_future.select_dtypes(include=["datetime64"]).columns
                if len(datetime_cols) > 0:
                    X_future = X_future.rename(columns={datetime_cols[0]: "ds"})

            # Add unique_id
            X_future["unique_id"] = "series_01"

            # Select columns
            X_future = X_future[["unique_id", "ds"] + self.covariate_names].head(horizon)

        # Predict using MLForecast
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
