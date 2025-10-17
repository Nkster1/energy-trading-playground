"""
ENTSO-E Dataset Implementations
================================

Concrete implementations of dataset modules for essential data types:
- Generation (actual generation by technology)
- Demand (actual load)
- Prices (day-ahead prices)
- Capacity (installed generation capacity)
"""

from functools import wraps

import pandas as pd

from energy_trading.data.entsoe_api.base_dataset import BaseDataset

# In your dataset_helpers.py or mappings.py file

# ==============================================================================
#  STEP 1: Define the Single Source of Truth for Technology Names
# ==============================================================================
# This maps all possible raw API names for technologies to a clean, unique key.
# This is the ONLY place you should need to edit for new technologies.
BASE_TECHNOLOGIES = {
    "Biomass": "biomass",
    "Fossil Gas": "fossil_gas",
    "Fossil Hard coal": "hard_coal",
    "Fossil Oil": "oil",
    "Fossil Brown coal/Lignite": "lignite",
    "Lignite": "lignite",  # Handle both forms
    "Fossil Coal-derived gas": "coal_gas",
    "Geothermal": "geothermal",
    "Hydro Pumped Storage": "hydro_pumped",
    "Hydro Run-of-river and poundage": "hydro_run_of_river",
    "Hydro Water Reservoir": "hydro_reservoir",
    "Marine": "marine",
    "Nuclear": "nuclear",
    "Other": "other",
    "Other renewable": "other_renewable",
    "Solar": "solar",
    "Waste": "waste",
    "Wind Offshore": "wind_offshore",
    "Wind Onshore": "wind_onshore",
}

# Define technologies that ONLY appear in the capacity query
CAPACITY_ONLY_TECHNOLOGIES = {
    "Energy storage": "energy_storage",
    "Fossil Oil shale": "oil_shale",
    "Fossil Peat": "peat",
}


# ==============================================================================
#  STEP 2: Programmatically Build the Final, Comprehensive Map
# ==============================================================================
# This creates the final mapping dictionary by combining the base technologies
# with the different suffixes returned by the API.

TECHNOLOGY_COLUMN_MAP = {}

# Populate the map from the base technologies
for api_name, clean_name in BASE_TECHNOLOGIES.items():
    # 1. Simple mapping (for raw capacity names)
    TECHNOLOGY_COLUMN_MAP[api_name] = clean_name

    # 2. Flattened generation names (e.g., 'Biomass_Actual Aggregated')
    TECHNOLOGY_COLUMN_MAP[f"{api_name}_Actual Aggregated"] = clean_name

    # 3. Flattened consumption names (e.g., 'Biomass_Actual Consumption')
    TECHNOLOGY_COLUMN_MAP[f"{api_name}_Actual Consumption"] = f"{clean_name}_consumption"

# Add the capacity-only technologies
for api_name, clean_name in CAPACITY_ONLY_TECHNOLOGIES.items():
    TECHNOLOGY_COLUMN_MAP[api_name] = clean_name

# This TECHNOLOGY_COLUMN_MAP is now the comprehensive dictionary you will use.
# It correctly handles all the variations from the API.


def ensure_datetime_index(fetch_func):
    """
    Decorator that ensures the DataFrame returned by a fetch function has a
    proper, timezone-aware DatetimeIndex (UTC).
    """

    @wraps(fetch_func)
    def wrapper(self, *args, **kwargs):
        # Call the original fetch function (e.g., query_generation)
        df = fetch_func(self, *args, **kwargs)

        if df.empty:
            return df

        # Check if the index is already the correct type
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                # Convert the index to datetime and standardize to UTC
                df.index = pd.to_datetime(df.index, utc=True)
            except (ValueError, TypeError) as e:
                # If conversion fails, it's a critical error
                raise TypeError(
                    f"Could not convert index to DatetimeIndex in {fetch_func.__name__}. "
                    f"Index starts with: {df.index[0]}. Error: {e}"
                )

        # Standardize the index name
        df.index.name = "timestamp"

        return df

    return wrapper


def _sanitize_api_output(fetch_func):
    """
    Decorator to clean the output of a fetch_raw method.

    Handles common inconsistencies from the entsoe-py library:
    - Converts Series to DataFrame with a default name
    - Flattens MultiIndex columns by concatenating levels
    - Replaces any None column names with generic names
    """

    @wraps(fetch_func)
    def wrapper(self, *args, **kwargs):
        # Call the original fetch_raw method
        df = fetch_func(self, *args, **kwargs)

        # 1. Handle Series to DataFrame conversion
        if isinstance(df, pd.Series):
            # Use series name if available, otherwise use generic name
            name = df.name if df.name is not None else "value"
            df = df.to_frame(name=name)

        # 2. Flatten MultiIndex columns by joining levels
        # API returns MultiIndex like ('Biomass', 'Actual Aggregated')
        if isinstance(df.columns, pd.MultiIndex):
            # Join all levels with underscore, filtering out None
            df.columns = ["_".join(str(x) for x in col if x is not None) for col in df.columns]

        # 3. Handle unnamed columns (None values)
        if not df.empty and None in df.columns:
            df.columns = [col if col is not None else f"unnamed_col_{i}" for i, col in enumerate(df.columns)]

        return df

    return wrapper


class TechnologyDataMixin:
    """
    Mixin to standardize columns for generation and capacity datasets.

    Provides a shared _standardize_columns implementation that prefixes
    technology names with the appropriate data type (e.g., 'gen_' or
    'capacity_').
    """

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize technology column names with a class-specific prefix.

        The prefix is determined by get_data_type() (e.g., 'generation'
        becomes 'gen_').

        Handles flattened MultiIndex columns like 'Biomass_Actual Aggregated'
        by extracting just the technology name.
        """
        if df.empty:
            return df

        # Get prefix from the data type
        data_type = self.get_data_type()
        if data_type in ["generation", "capacity"]:
            prefix = f"{data_type[:3]}_"
        else:
            prefix = f"{data_type}_"

        # Create mapping with the correct prefix
        # Do direct lookup in TECHNOLOGY_COLUMN_MAP
        column_mapping = {}
        for col in df.columns:
            # Check if this exact column name is in our mapping
            if col in TECHNOLOGY_COLUMN_MAP:
                std_name = TECHNOLOGY_COLUMN_MAP[col]
                column_mapping[col] = f"{prefix}{std_name}"

        return df.rename(columns=column_mapping)


class GenerationDataset(TechnologyDataMixin, BaseDataset):
    """
    Fetches actual generation data by production type.

    Returns data with columns like: gen_solar, gen_wind_offshore,
    gen_fossil_gas, etc.
    """

    def get_data_type(self) -> str:
        return "generation"

    @_sanitize_api_output
    @ensure_datetime_index
    def fetch_raw(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Fetch actual generation data from ENTSO-E API.

        Args:
            country: Country code
            start: Start timestamp
            end: End timestamp

        Returns:
            DataFrame with generation by technology type

        Raises:
            Exception: If API call fails
        """
        return self.client.query_generation(country, start=start, end=end)


class DemandDataset(BaseDataset):
    """
    Fetches actual electricity demand (load) data.

    Returns data with column: demand
    """

    def get_data_type(self) -> str:
        return "demand"

    @_sanitize_api_output
    @ensure_datetime_index
    def fetch_raw(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Fetch actual load data from ENTSO-E API.

        Args:
            country: Country code
            start: Start timestamp
            end: End timestamp

        Returns:
            DataFrame with actual load

        Raises:
            Exception: If API call fails
        """
        return self.client.query_load(country, start=start, end=end)

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize demand column names.
        """
        if df.empty:
            return df

        # Map 'Actual Load' to 'demand'
        return df.rename(columns={"Actual Load": "demand"})


class PriceDataset(BaseDataset):
    """
    Fetches day-ahead electricity prices.

    Returns data with column: price (EUR/MWh)
    """

    def get_data_type(self) -> str:
        return "prices"

    @_sanitize_api_output
    @ensure_datetime_index
    def fetch_raw(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Fetch day-ahead prices from ENTSO-E API.

        Args:
            country: Country code (or bidding zone like 'DE_LU')
            start: Start timestamp
            end: End timestamp

        Returns:
            DataFrame with prices

        Raises:
            Exception: If API call fails
        """
        return self.client.query_day_ahead_prices(country, start=start, end=end)

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize price column names.

        Expects the DataFrame to have exactly one column containing price
        data.
        """
        if df.empty:
            return df

        # Verify structure, value and the original bidding zone
        if len(df.columns) != 2:
            raise ValueError(
                f"Expected DataFrame with 2 column for prices, got {len(df.columns)}. Columns: {list(df.columns)}"
            )

        # Rename to 'price'
        return df.rename(columns={df.columns[0]: "price"})


class CapacityDataset(TechnologyDataMixin, BaseDataset):
    """
    Fetches installed generation capacity by technology.

    Note: Capacity data is typically annual and needs forward-filling.
    Special handling: Bidding zones (e.g., 'DE_LU') must be split into
    individual countries ('DE', 'LU') as the API only provides capacity
    data at country level.

    Returns data with columns like: cap_solar, cap_wind_offshore,
    cap_fossil_gas, etc.
    """

    # Mapping of bidding zones to their constituent countries
    BIDDING_ZONE_TO_COUNTRIES = {
        "DE_LU": ["DE", "LU"],
        "DE_AT_LU": ["DE", "AT", "LU"],
        "IT_NORD": ["IT"],
        "IT_CNOR": ["IT"],
        "IT_CSUD": ["IT"],
        "IT_SUD": ["IT"],
        "IT_SICI": ["IT"],
        "IT_SARD": ["IT"],
        # Add more bidding zone mappings as needed
    }

    def get_data_type(self) -> str:
        return "capacity"

    @_sanitize_api_output
    @ensure_datetime_index
    def fetch_raw(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Fetch installed capacity data from ENTSO-E API.

        Special handling: If country is a bidding zone with multiple countries,
        fetches data for each constituent country and aggregates (sums) the
        capacities.

        Args:
            country: Country code or bidding zone
            start: Start timestamp
            end: End timestamp

        Returns:
            DataFrame with installed capacity by technology

        Raises:
            Exception: If API call fails
        """
        # Check if this is a multi-country bidding zone
        if country in self.BIDDING_ZONE_TO_COUNTRIES:
            countries = self.BIDDING_ZONE_TO_COUNTRIES[country]

            # Fetch capacity for each constituent country
            country_dfs = []
            for ctry in countries:
                df = self.client.query_installed_generation_capacity(ctry, start=start, end=end)
                country_dfs.append(df)

            # Aggregate capacities by summing
            # Use outer join to handle cases where countries have different
            # technologies
            if len(country_dfs) == 1:
                return country_dfs[0]
            # Sum capacities across countries
            combined = country_dfs[0]
            for df in country_dfs[1:]:
                combined = combined.add(df, fill_value=0)
            return combined
        # Single country query
        return self.client.query_installed_generation_capacity(country, start=start, end=end)

    @ensure_datetime_index
    def get_dataset(
        self, countries: list, start: str, end: str, target_granularity: str = "H", **kwargs
    ) -> pd.DataFrame:
        """
        Override base method to correctly expand multi-year sparse capacity
        data across the full requested time range.

        The API returns sparse annual snapshots (e.g., 3 rows for 3 years).
        This method expands them to the target frequency using intelligent
        forward-fill that respects year boundaries.

        Args:
            countries: List of country codes
            start: Start date (YYYYMMDD string or pd.Timestamp)
            end: End date (YYYYMMDD string or pd.Timestamp)
            target_granularity: Target frequency ('H', '15T', 'D', etc.)
            **kwargs: Additional arguments (use_cache, nan_strategy, etc.)

        Returns:
            DataFrame with capacity data expanded to target frequency
        """
        # 1. Get sparse DataFrame from base method
        # This contains ~1 row per year per country
        sparse_df = super().get_dataset(
            countries=countries, start=start, end=end, target_granularity=target_granularity, **kwargs
        )

        if sparse_df.empty:
            return sparse_df

        # 2. Define the full target index
        start_ts = self._parse_timestamp(start)
        end_ts = self._parse_timestamp(end)
        full_index = pd.date_range(
            start=start_ts, end=end_ts, freq=target_granularity, tz=self.timezone, name="timestamp"
        )

        # 3. Expand data, grouping by country to handle each separately
        def expand_group(group: pd.DataFrame) -> pd.DataFrame:
            """
            Expand sparse annual data to full target frequency.

            Uses index union + ffill to correctly propagate yearly values
            forward until the next year's data point.
            """
            # Combine sparse index with full index
            reindexed = group.reindex(group.index.union(full_index))

            # Group by year, then ffill/bfill *within each year's group*.
            # This prevents 2023 data from filling gaps in 2024, for example.
            filled = reindexed.groupby(lambda idx: idx.year).apply(lambda year_group: year_group.ffill().bfill())
            filled.index = filled.index.droplevel(0)

            # Select only target timestamps
            return filled.loc[full_index]

        # Apply expansion per country (critical for correctness)
        expanded_df = sparse_df.groupby("country").apply(expand_group).drop(columns="country", errors="ignore")

        # Now, with a predictable MultiIndex, we can easily transform it
        # to our desired final format.
        expanded_df = expanded_df.reset_index().set_index("timestamp")

        return expanded_df
