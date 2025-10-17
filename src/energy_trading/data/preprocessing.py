"""
Preprocessing utilities for forecasting using sklearn pipelines.

This module provides utilities for:
1. Covariate scaling and normalization using sklearn pipelines
2. Feature engineering for time series models
3. Lagged feature creation (Phase 2 time-travel prevention)

Key Principles:
- Fit on training data only
- Transform both training and future data
- Prevent data leakage
- Use sklearn pipelines for flexibility and composability
"""

from typing import List, Optional, Dict, Union
import polars as pl
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.impute import SimpleImputer


def create_covariate_pipeline(
    numeric_features: List[str],
    scaler_type: str = "standard",
    imputer_strategy: str = "median",
    scaler_per_feature: Optional[Dict[str, str]] = None,
) -> Pipeline:
    """
    Build a scikit-learn pipeline to preprocess covariates.

    This pipeline handles:
    1. Imputation of missing values for numeric features
    2. Scaling of numeric features (Standard, Robust, or MinMax)
    3. Allows different scalers for different feature groups

    Args:
        numeric_features: List of numeric column names to scale
        scaler_type: Default scaler ('standard', 'robust', 'minmax')
        imputer_strategy: Strategy for imputation ('median', 'mean',
                          'constant')
        scaler_per_feature: Optional dict mapping feature groups to
                            scaler types.
                            E.g., {'gen_': 'robust', 'demand': 'standard'}

    Returns:
        Pipeline: sklearn Pipeline ready to be fitted

    Example:
        >>> pipeline = create_covariate_pipeline(
        ...     numeric_features=['gen_solar', 'gen_wind', 'demand'],
        ...     scaler_type='standard'
        ... )
        >>> pipeline.fit(train_df[['gen_solar', 'gen_wind', 'demand']])
        >>> X_scaled = pipeline.transform(test_df[...])
    """
    # If scaler_per_feature not provided, use single scaler for all
    if scaler_per_feature is None:
        scaler = _get_scaler(scaler_type)

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=imputer_strategy)),
                ("scaler", scaler),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[("num", numeric_transformer, numeric_features)],
            remainder="drop",  # Drop non-specified columns
        )

    else:
        # Create separate transformers for each feature group
        transformers = []

        for feature_prefix, scaler_name in scaler_per_feature.items():
            # Find matching features
            matching_features = [f for f in numeric_features if f.startswith(feature_prefix)]

            if matching_features:
                scaler = _get_scaler(scaler_name)
                transformer = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy=imputer_strategy)),
                        ("scaler", scaler),
                    ]
                )
                transformers.append((f"{feature_prefix}_pipeline", transformer, matching_features))

        # Add default transformer for remaining features
        handled_features = set()
        for _, _, features in transformers:
            handled_features.update(features)

        remaining_features = [f for f in numeric_features if f not in handled_features]

        if remaining_features:
            scaler = _get_scaler(scaler_type)
            transformer = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy=imputer_strategy)),
                    ("scaler", scaler),
                ]
            )
            transformers.append(("default_pipeline", transformer, remaining_features))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    full_pipeline = Pipeline(steps=[("preprocessor", preprocessor)])

    return full_pipeline


def _get_scaler(scaler_type: str):
    """Get scaler instance by name."""
    if scaler_type == "standard":
        return StandardScaler()
    elif scaler_type == "robust":
        return RobustScaler()
    elif scaler_type == "minmax":
        return MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler_type: {scaler_type}. Choose from: 'standard', 'robust', 'minmax'")


def create_lagged_features(
    df: pl.DataFrame,
    target_col: str,
    lags: List[int],
) -> pl.DataFrame:
    """
    Create lagged features for time series forecasting.

    This is a Phase 2 solution for avoiding time-travel bias:
    instead of using future actual values, use past values as proxy.

    Args:
        df: Dataframe with timestamp and target column
        target_col: Column to create lags for
        lags: List of lag periods (e.g., [24, 168] for 1 day, 1 week)

    Returns:
        pl.DataFrame: Original df with additional lag columns

    Example:
        >>> df_with_lags = create_lagged_features(
        ...     df, 'gen_solar', lags=[24, 168]
        ... )
        >>> # Creates columns: gen_solar_lag24, gen_solar_lag168
    """
    df_out = df.clone()

    for lag in lags:
        lag_col_name = f"{target_col}_lag{lag}"
        df_out = df_out.with_columns(pl.col(target_col).shift(lag).alias(lag_col_name))

    return df_out


def create_rolling_features(
    df: pl.DataFrame,
    target_col: str,
    windows: List[int],
    agg_funcs: List[str] = ["mean"],
) -> pl.DataFrame:
    """
    Create rolling window features.

    Args:
        df: Dataframe with timestamp and target column
        target_col: Column to compute rolling features for
        windows: List of window sizes (e.g., [24, 168])
        agg_funcs: Aggregation functions ('mean', 'std', 'min', 'max')

    Returns:
        pl.DataFrame: Original df with additional rolling feature columns

    Example:
        >>> df_with_rolling = create_rolling_features(
        ...     df, 'gen_solar', windows=[24, 168],
        ...     agg_funcs=['mean', 'std']
        ... )
        >>> # Creates: gen_solar_roll24_mean, gen_solar_roll24_std, etc.
    """
    df_out = df.clone()

    for window in windows:
        for agg_func in agg_funcs:
            col_name = f"{target_col}_roll{window}_{agg_func}"

            if agg_func == "mean":
                df_out = df_out.with_columns(pl.col(target_col).rolling_mean(window_size=window).alias(col_name))
            elif agg_func == "std":
                df_out = df_out.with_columns(pl.col(target_col).rolling_std(window_size=window).alias(col_name))
            elif agg_func == "min":
                df_out = df_out.with_columns(pl.col(target_col).rolling_min(window_size=window).alias(col_name))
            elif agg_func == "max":
                df_out = df_out.with_columns(pl.col(target_col).rolling_max(window_size=window).alias(col_name))
            else:
                raise ValueError(f"Unknown aggregation function: {agg_func}")

    return df_out


def create_time_features(
    df: pl.DataFrame,
    timestamp_col: str = "ds",
) -> pl.DataFrame:
    """
    Create cyclical time features from timestamp.

    Creates:
    - hour (0-23)
    - day_of_week (0-6, Monday=0)
    - month (1-12)
    - hour_sin, hour_cos (cyclical encoding)
    - dow_sin, dow_cos (cyclical encoding)

    Args:
        df: Dataframe with timestamp column
        timestamp_col: Name of timestamp column

    Returns:
        pl.DataFrame: Original df with additional time features
    """
    df_out = df.with_columns([
        pl.col(timestamp_col).dt.hour().alias("hour"),
        pl.col(timestamp_col).dt.weekday().alias("day_of_week"),
        pl.col(timestamp_col).dt.month().alias("month"),
    ])

    # Add cyclical encodings
    df_out = df_out.with_columns([
        # Hour (24-hour cycle)
        (2 * np.pi * pl.col("hour") / 24).sin().alias("hour_sin"),
        (2 * np.pi * pl.col("hour") / 24).cos().alias("hour_cos"),
        # Day of week (7-day cycle)
        (2 * np.pi * pl.col("day_of_week") / 7).sin().alias("dow_sin"),
        (2 * np.pi * pl.col("day_of_week") / 7).cos().alias("dow_cos"),
    ])

    return df_out
