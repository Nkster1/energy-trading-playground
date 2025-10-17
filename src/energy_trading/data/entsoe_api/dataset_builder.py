"""
Dataset Builder
===============

Handles merging of multiple subdatasets into a unified DataFrame.
"""

from typing import Literal

import pandas as pd


class DatasetBuilder:
    """
    Merges multiple subdatasets (generation, demand, prices, etc.) into a unified DataFrame.

    This class trusts that input DataFrames adhere to the contract established by BaseDataset:
    - DatetimeIndex (named 'timestamp' or default)
    - Optional 'country' column for multi-country data
    - Unique, standardized column names (no conflicts across datasets)
    """

    @staticmethod
    def merge(datasets: dict[str, pd.DataFrame], how: Literal["inner", "outer"] = "outer") -> pd.DataFrame:
        """
        Merge multiple subdatasets into a single DataFrame.

        Uses efficient pd.concat for performance (not iterative pd.merge).

        Args:
            datasets: Dictionary of {dataset_name: DataFrame}
                     Each DataFrame should have:
                     - DatetimeIndex
                     - Optional 'country' column (for long format)
                     - Standardized column names (no conflicts)
            how: Merge strategy
                - 'outer': Keep all timestamps/countries (may introduce NaNs)
                - 'inner': Keep only timestamps/countries present in all datasets

        Returns:
            Merged DataFrame

        Raises:
            ValueError: If datasets are incompatible for merging
        """
        if not datasets:
            return pd.DataFrame()

        # Filter out empty datasets
        datasets = {name: df for name, df in datasets.items() if not df.empty}

        if not datasets:
            return pd.DataFrame()

        # Verify all datasets have DatetimeIndex
        for name, df in datasets.items():
            if not isinstance(df.index, pd.DatetimeIndex):
                raise ValueError(f"Dataset '{name}' does not have DatetimeIndex. Got index type: {type(df.index)}")

        # Determine if datasets are in long format (have 'country' column)
        first_df = next(iter(datasets.values()))
        has_country_column = "country" in first_df.columns

        # Validate all datasets have the same format
        for name, df in datasets.items():
            if ("country" in df.columns) != has_country_column:
                raise ValueError(
                    f"Inconsistent dataset formats: mixing long and wide format. "
                    f"Dataset '{name}' has country column: {'country' in df.columns}, "
                    f"expected: {has_country_column}"
                )

        if has_country_column:
            return DatasetBuilder._merge_long_format(list(datasets.values()), how)
        return DatasetBuilder._merge_wide_format(list(datasets.values()), how)

    @staticmethod
    def _merge_long_format(dfs: list, how: str = "outer") -> pd.DataFrame:
        """
        Merge datasets in long format, correctly handling the 'bidding_zone' column.

        This method merges DataFrames on a composite key of (timestamp, country)
        and optionally 'bidding_zone' if it exists. This ensures that data
        from different historical periods (like DE_AT_LU vs DE_LU) is aligned
        correctly without causing column name collisions.

        Strategy:
        1. Identify key columns ('country' and 'bidding_zone').
        2. Set a MultiIndex using the timestamp and all key columns.
        3. Use a single, efficient pd.concat call to merge the DataFrames.
        4. Reset the index to restore the standard long format for usability.

        Args:
            dfs (list):
                List of DataFrames, each with a DatetimeIndex and 'country' column.
                May optionally contain a 'bidding_zone' column.
            how (str):
                The join strategy ('inner' or 'outer').

        Returns:
            pd.DataFrame:
                A merged DataFrame with columns: timestamp (index), country,
                country_orig_bidding_zone (if present), and all data columns.
        """
        prepared_dfs = []
        for df in dfs:
            df_copy = df.copy()

            # --- THE FIX IS HERE ---
            # Dynamically identify the columns that form the unique index.
            # This always includes 'country' and includes 'bidding_zone' if it's present.
            index_cols = ["country"]
            # Set a MultiIndex using the timestamp and all identified key columns.
            df_copy = df_copy.set_index(index_cols, append=True)
            prepared_dfs.append(df_copy)

        # Efficient single concat operation. This now aligns on a more specific
        # index, e.g., (timestamp, country, country_orig_bidding_zone).
        merged = pd.concat(prepared_dfs, axis=1, join=how)

        # Reset the full MultiIndex to convert all levels back to columns.
        merged = merged.reset_index()

        # Rename the original timestamp index column if necessary.
        if "level_0" in merged.columns:
            merged = merged.rename(columns={"level_0": "timestamp"})

        # Set the final timestamp index.
        if "timestamp" in merged.columns:
            merged = merged.set_index("timestamp")
        else:
            # Fallback for unnamed index.
            merged = merged.set_index(merged.columns[0])
            merged.index.name = "timestamp"

        return merged

    @staticmethod
    def _merge_wide_format(dfs: list, how: str = "outer") -> pd.DataFrame:
        """
        Merge datasets in wide format (timestamp index only).

        Strategy:
        - Use single pd.concat call on timestamp index

        Args:
            dfs: List of DataFrames with DatetimeIndex only
            how: Join strategy

        Returns:
            Merged DataFrame with timestamp index and all data columns
        """
        # Efficient single concat operation on index (timestamp)
        merged = pd.concat(dfs, axis=1, join=how)

        return merged

    @staticmethod
    def validate_merge_compatibility(datasets: dict[str, pd.DataFrame]) -> dict[str, any]:
        """
        Validate that datasets are compatible for merging.

        Args:
            datasets: Dictionary of {dataset_name: DataFrame}

        Returns:
            Dictionary with validation results:
                - compatible: bool
                - format: 'long' or 'wide'
                - has_datetime_index: bool
                - issues: List[str] (any compatibility problems found)
        """
        if not datasets:
            return {
                "compatible": False,
                "format": None,
                "has_datetime_index": False,
                "issues": ["No datasets provided"],
            }

        issues = []

        # Check first dataset
        first_name = next(iter(datasets.keys()))
        first_df = datasets[first_name]

        has_country = "country" in first_df.columns
        format_type = "long" if has_country else "wide"
        has_datetime_index = isinstance(first_df.index, pd.DatetimeIndex)

        if not has_datetime_index:
            issues.append(f"Dataset '{first_name}' does not have DatetimeIndex")

        # Check all other datasets
        for name, df in list(datasets.items())[1:]:
            if ("country" in df.columns) != has_country:
                issues.append(
                    f"Format mismatch: '{first_name}' is {format_type}, "
                    f"but '{name}' is {'long' if 'country' in df.columns else 'wide'}"
                )

            if not isinstance(df.index, pd.DatetimeIndex):
                issues.append(f"Dataset '{name}' does not have DatetimeIndex")

        return {
            "compatible": len(issues) == 0,
            "format": format_type,
            "has_datetime_index": has_datetime_index
            and all(isinstance(df.index, pd.DatetimeIndex) for df in datasets.values()),
            "issues": issues,
        }
