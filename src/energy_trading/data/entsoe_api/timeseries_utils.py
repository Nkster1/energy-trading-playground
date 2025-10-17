"""
Timeseries Utilities
====================

Utility classes for handling time series data: resampling, timezone alignment,
and basic data validation.
"""

from typing import Literal

import numpy as np
import pandas as pd


class TimeseriesResampler:
    """
    Handles time granularity conversions for different data types.

    Different data types require different aggregation methods:
    - Generation/Demand: sum (MW over period → MWh)
    - Prices: mean (intensive property)
    - Capacity: first (time-invariant within period)
    - Flows: sum (MW → MWh)
    """

    # Default aggregation methods for different data types
    AGGREGATION_METHODS = {
        "generation": "sum",
        "demand": "sum",
        "capacity": "first",
        "prices": "mean",
        "flows": "sum",
    }

    @classmethod
    def resample(
        cls,
        df: pd.DataFrame,
        target_freq: str,
        data_type: Literal["generation", "demand", "capacity", "prices", "flows"],
        method: str | None = None,
    ) -> pd.DataFrame:
        """
        Resample a DataFrame to a target frequency with robust handling for mixed data types.

        This method intelligently separates numeric columns from non-numeric ones
        (e.g., 'country', 'bidding_zone'). It applies the specified numeric
        aggregation (like 'mean' or 'sum') to the numeric data, while using a
        sensible default ('first') for non-numeric data. This prevents errors
        when trying to perform mathematical operations on text columns.

        Special Handling for Capacity Data:
        For the 'capacity' data type, this method uses forward-filling (`ffill`)
        instead of aggregation. This is because capacity data often consists of
        sparse annual snapshots that need to be propagated forward to create a
        continuous time series at a higher frequency (e.g., annual to hourly).

        Args:
            df (pd.DataFrame):
                The input DataFrame, which must have a DatetimeIndex.
            target_freq (str):
                The target frequency for resampling, e.g., '15T', 'H', 'D'.
            data_type (Literal['generation', ...]):
                The type of data being processed. This determines the default
                aggregation method for numeric columns and triggers special
                handling for 'capacity'.
            method (Optional[str], optional):
                An explicit aggregation method to use for numeric columns, which
                overrides the default for the given data_type.
                Options include 'sum', 'mean', 'first', 'last', 'min', 'max'.
                Defaults to None.

        Returns:
            pd.DataFrame:
                A new DataFrame resampled to the target frequency, with the
                original column order preserved.

        Raises:
            ValueError:
                If the input DataFrame does not have a DatetimeIndex or if an
                unsupported aggregation method is provided.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex for resampling")

        if df.empty:
            return df.copy()

        # --- Special Handling for Capacity Upsampling ---
        # Sparse annual data must be forward-filled, not aggregated.
        if data_type == "capacity":
            return df.resample(target_freq).ffill()

        # --- Standard Aggregation for All Other Data Types ---

        # 1. Determine the aggregation method for numeric columns
        numeric_method = method if method is not None else cls.AGGREGATION_METHODS.get(data_type, "mean")

        # 2. Separate numeric and non-numeric columns
        numeric_cols = df.select_dtypes(include=np.number)
        non_numeric_cols = df.select_dtypes(exclude=np.number)

        resampled_parts = []

        # 3. Resample numeric columns with the specified method
        if not numeric_cols.empty:
            resampler = numeric_cols.resample(target_freq)
            if hasattr(resampler, numeric_method):
                resampled_numeric = getattr(resampler, numeric_method)()
                resampled_parts.append(resampled_numeric)
            else:
                raise ValueError(f"Unsupported numeric aggregation method: '{numeric_method}'")

        # 4. Resample non-numeric columns with a sensible default ('first')
        if not non_numeric_cols.empty:
            resampled_non_numeric = non_numeric_cols.resample(target_freq).first()
            resampled_parts.append(resampled_non_numeric)

        # Handle edge case where no columns could be resampled
        if not resampled_parts:
            start = df.index.min()
            end = df.index.max()
            new_index = pd.date_range(start=start, end=end, freq=target_freq)
            return pd.DataFrame(index=new_index)

        # 5. Join the resampled parts back together
        final_df = pd.concat(resampled_parts, axis=1)

        # Reorder columns to match the original DataFrame for consistency
        return final_df.reindex(columns=df.columns)

    @staticmethod
    def align_timezone(df: pd.DataFrame, target_tz: str) -> pd.DataFrame:
        """
        Align DataFrame to target timezone.

        Args:
            df: Input DataFrame with DatetimeIndex
            target_tz: Target timezone (e.g., 'Europe/Berlin', 'UTC')

        Returns:
            DataFrame with timezone-aligned index
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            utc_index = pd.to_datetime(df.index, utc=True)
            # Step 2: Convert from UTC to the desired target timezone.
            df.index = utc_index.tz_convert(target_tz)
            return df

        if df.index.tz is None:
            # Localize naive index
            df.index = df.index.tz_localize(target_tz)
        else:
            # Convert to target timezone
            df.index = df.index.tz_convert(target_tz)

        return df

    @staticmethod
    def infer_native_frequency(df: pd.DataFrame) -> str | None:
        """
        Infer the native frequency of a DataFrame.

        Args:
            df: DataFrame with DatetimeIndex

        Returns:
            Frequency string (e.g., 'H', '15T') or None if irregular
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            return None

        try:
            return pd.infer_freq(df.index)
        except:
            return None


class DataValidator:
    """
    Provides basic data validation and NaN handling strategies.
    """

    # Class-level constant for all special flag column suffixes
    _FLAG_SUFFIXES = ("_is_missing", "_was_filled", "_is_outlier")

    @classmethod
    def _get_feature_columns(cls, df: pd.DataFrame) -> list[str]:
        """
        Get columns that are not flag columns.

        Args:
            df: Input DataFrame

        Returns:
            List of column names that don't end with flag suffixes
        """
        return [col for col in df.columns if not col.endswith(cls._FLAG_SUFFIXES)]

    @classmethod
    def handle_nans(
        cls,
        df: pd.DataFrame,
        strategy: Literal["zero", "interpolate", "ffill", "bfill", "drop", "flag_only"] = "zero",
        max_gap: int = 6,
        add_flags: bool = False,
    ) -> pd.DataFrame:
        """
        Apply NaN handling strategy to DataFrame.

        Args:
            df: Input DataFrame
            strategy: Strategy to use (default: 'zero')
                - 'zero': Fill NaN values with 0
                - 'interpolate': Linear interpolation for gaps <= max_gap
                - 'ffill': Forward fill for gaps <= max_gap
                - 'bfill': Backward fill for gaps <= max_gap
                - 'drop': Drop rows with any NaN
                - 'flag_only': Keep NaN but add indicator columns
            max_gap: Maximum gap size to fill (in records) - not used for 'zero' strategy
            add_flags: If True, add boolean columns indicating filled values

        Returns:
            DataFrame with NaNs handled according to strategy
        """
        if len(df) == 0:
            return df

        df = df.copy()

        # Get feature columns (excluding existing flag columns)
        feature_cols = cls._get_feature_columns(df)

        # Track original NaNs if adding flags
        if add_flags:
            original_nans = {}
            for col in feature_cols:
                original_nans[col] = df[col].isna()

        # Apply strategy to feature columns only
        if strategy == "zero":
            df[feature_cols].fillna(0, inplace=True)

        elif strategy == "interpolate":
            df[feature_cols] = df[feature_cols].interpolate(method="linear", limit=max_gap, limit_direction="both")

        elif strategy == "ffill":
            df[feature_cols] = df[feature_cols].fillna(method="ffill", limit=max_gap)

        elif strategy == "bfill":
            df[feature_cols] = df[feature_cols].fillna(method="bfill", limit=max_gap)

        elif strategy == "drop":
            # Drop rows where any feature column has NaN
            df = df.dropna(subset=feature_cols)
            return df

        elif strategy == "flag_only":
            # Just add flags, don't fill
            for col in feature_cols:
                df[f"{col}_is_missing"] = df[col].isna()
            return df

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Add flags if requested
        if add_flags and strategy != "drop":
            for col in feature_cols:
                if col in original_nans:
                    df[f"{col}_was_filled"] = original_nans[col] & df[col].notna()

        return df

    @classmethod
    def detect_outliers(
        cls, df: pd.DataFrame, method: Literal["iqr", "zscore"] = "iqr", threshold: float = 3.0, flag_only: bool = True
    ) -> pd.DataFrame:
        """
        Detect outliers in numeric columns.

        Args:
            df: Input DataFrame
            method: Detection method
                - 'iqr': Interquartile range (threshold = multiple of IQR)
                - 'zscore': Z-score (threshold = number of std deviations)
            threshold: Threshold value for outlier detection
            flag_only: If True, only add flag columns; if False, set outliers to NaN

        Returns:
            DataFrame with outliers flagged or removed
        """
        df = df.copy()

        # Get numeric feature columns only (excluding flag columns)
        numeric_df = df.select_dtypes(include=[np.number])
        feature_cols = cls._get_feature_columns(numeric_df)

        for col in feature_cols:
            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                is_outlier = (df[col] < lower_bound) | (df[col] > upper_bound)

            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                if std == 0:
                    is_outlier = pd.Series(False, index=df.index)
                else:
                    z_scores = np.abs((df[col] - mean) / std)
                    is_outlier = z_scores > threshold

            else:
                raise ValueError(f"Unknown method: {method}")

            if flag_only:
                df[f"{col}_is_outlier"] = is_outlier
            else:
                df.loc[is_outlier, col] = np.nan

        return df

    @staticmethod
    def validate_index(df: pd.DataFrame, expected_freq: str | None = None) -> dict[str, any]:
        """
        Validate DataFrame index properties.

        Args:
            df: DataFrame to validate
            expected_freq: Expected frequency (e.g., 'H', '15T')

        Returns:
            Dictionary with validation results:
                - has_datetime_index: bool
                - is_sorted: bool
                - has_duplicates: bool
                - has_gaps: bool
                - inferred_freq: str or None
                - matches_expected: bool (if expected_freq provided)
        """
        results = {
            "has_datetime_index": isinstance(df.index, pd.DatetimeIndex),
            "is_sorted": df.index.is_monotonic_increasing,
            "has_duplicates": df.index.has_duplicates,
        }

        if results["has_datetime_index"]:
            inferred_freq = TimeseriesResampler.infer_native_frequency(df)
            results["inferred_freq"] = inferred_freq

            # Check for gaps (if sorted and no duplicates)
            if results["is_sorted"] and not results["has_duplicates"]:
                if inferred_freq:
                    expected_length = len(pd.date_range(start=df.index.min(), end=df.index.max(), freq=inferred_freq))
                    results["has_gaps"] = len(df) < expected_length
                else:
                    results["has_gaps"] = None  # Can't determine
            else:
                results["has_gaps"] = None

            # Check if matches expected
            if expected_freq:
                results["matches_expected"] = inferred_freq == expected_freq
        else:
            results["inferred_freq"] = None
            results["has_gaps"] = None
            if expected_freq:
                results["matches_expected"] = False

        return results

    @classmethod
    def get_quality_report(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate data quality report for DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with quality metrics per column
        """
        report = []

        # Only report on feature columns, not flag columns
        feature_cols = cls._get_feature_columns(df)

        for col in feature_cols:
            metrics = {
                "column": col,
                "dtype": df[col].dtypes,
                "count": len(df[col]),
                "missing": df[col].isna().sum(),
                "missing_pct": 100 * df[col].isna().sum() / len(df[col]) if len(df[col]) > 0 else 0,
            }

            if pd.api.types.is_numeric_dtype(df[col]):
                metrics.update({
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                    "min": df[col].min(),
                    "max": df[col].max(),
                    "zeros": (df[col] == 0).sum(),
                    "negatives": (df[col] < 0).sum(),
                })

            report.append(metrics)

        return pd.DataFrame(report)
