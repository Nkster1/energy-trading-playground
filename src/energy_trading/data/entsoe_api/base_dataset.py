"""
Base Dataset Class
==================

Abstract base class for all ENTSO-E dataset modules.
Provides common interface for data fetching, caching, and processing.
"""

from abc import ABC, abstractmethod

import pandas as pd
from entsoe import EntsoePandasClient

from energy_trading.data.entsoe_api.raw_data_cache import RawDataCache
from energy_trading.data.entsoe_api.timeseries_utils import DataValidator, TimeseriesResampler

# Use None for open-ended ranges (representing "until the beginning/end of time")
BIDDING_ZONE_HISTORY = {
    # The user asks for 'DE_LU', and we resolve it to the correct historical codes
    "DE_LU": [
        ("DE_AT_LU", None, pd.Timestamp("2018-09-30", tz="Europe/Berlin")),
        ("DE_LU", pd.Timestamp("2018-10-01", tz="Europe/Berlin"), None),
    ],
    # We must also handle requests for 'AT' correctly
    "AT": [
        ("DE_AT_LU", None, pd.Timestamp("2018-09-30", tz="Europe/Berlin")),
        ("AT", pd.Timestamp("2018-10-01", tz="Europe/Berlin"), None),
    ],
    # Add other evolving zones here in the future
}


class BaseDataset(ABC):
    """
    Abstract base class for ENTSO-E dataset modules.

    Each dataset module (Generation, Demand, Prices, etc.) should inherit from
    this class and implement the required abstract methods.

    Attributes:
        client: EntsoePandasClient instance
        cache: RawDataCache instance
        timezone: Default timezone for data
    """

    def __init__(self, client: EntsoePandasClient, cache: RawDataCache, timezone: str = "Europe/Berlin"):
        """
        Initialize the dataset module.

        Args:
            client: ENTSO-E API client
            cache: Cache manager
            timezone: Default timezone for data (default: 'Europe/Berlin')
        """
        self.client = client
        self.cache = cache
        self.timezone = timezone

    @abstractmethod
    def fetch_raw(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """
        Fetch raw data from ENTSO-E API for a single country.

        This method must be implemented by subclasses.

        Args:
            country: Country code
            start: Start timestamp (timezone-aware)
            end: End timestamp (timezone-aware)

        Returns:
            DataFrame with raw data (must have DatetimeIndex)
        """
        pass

    @abstractmethod
    def get_data_type(self) -> str:
        """
        Get the data type identifier for this dataset.

        Used for both:
        - Cache management (query_id)
        - Resampling method selection

        Returns:
            Data type string ('generation', 'demand', 'prices', 'capacity', 'flows')
        """
        pass

    @abstractmethod
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize raw column names from the API to a consistent format.

        This method maps API-specific column names to standardized names used
        throughout the application. For example:
        - 'Actual Generation Output' -> 'generation'
        - 'Wind Offshore' -> 'wind_offshore'
        - 'Day-ahead Price' -> 'price'

        Args:
            df: Input DataFrame with raw column names from the API

        Returns:
            DataFrame with standardized column names
        """
        pass

    def _parse_timestamp(self, date_str: str) -> pd.Timestamp:
        """
        Robustly parse a date string to a timezone-aware timestamp.

        Args:
            date_str: Date string (various formats supported)

        Returns:
            Timezone-aware timestamp in self.timezone
        """
        ts = pd.Timestamp(date_str)

        if ts.tz is None:
            # Naive timestamp - localize to our timezone
            ts = ts.tz_localize(self.timezone)
        else:
            # Already timezone-aware - convert to our timezone
            ts = ts.tz_convert(self.timezone)

        return ts

    def get_dataset(
        self,
        countries: list[str],
        start: str,
        end: str,
        target_granularity: str = "H",
        use_cache: bool = True,
        nan_strategy: str = "zero",
    ) -> pd.DataFrame:
        """
        Get dataset for multiple countries with optional caching and resampling.

        Returns a long-format DataFrame with columns indexed by timestamp and country.

        Args:
            countries: List of country codes
            start: Start date (YYYYMMDD format or ISO string)
            end: End date (YYYYMMDD format or ISO string)
            target_granularity: Target frequency ('15T', 'H', 'D', etc.)
            use_cache: Whether to use cached data
            nan_strategy: Strategy for handling NaNs ('zero', 'interpolate', 'ffill', etc.)

        Returns:
            DataFrame with columns: timestamp (index), country, and data columns
        """
        # Parse dates robustly
        start_ts = self._parse_timestamp(start)
        end_ts = self._parse_timestamp(end)

        all_country_dfs = []

        for country in countries:
            # Resolve the country code into one or more historical sub-queries
            sub_queries = self._resolve_historical_codes(country, start_ts, end_ts)

            country_period_dfs = []
            for actual_code, sub_start, sub_end in sub_queries:
                # Use the existing, robust cache/fetch logic for each sub-query
                df_period = self.cache.get_or_fetch(
                    query_id=self.get_data_type(),
                    country=actual_code,
                    start=sub_start,
                    end=sub_end,
                    fetch_func=lambda s, e, c=actual_code: self.fetch_raw(c, s, e),
                )
                if df_period is not None and not df_period.empty:
                    df_period[f"orig_bidding_zone_{self.get_data_type()}"] = actual_code
                    country_period_dfs.append(df_period)

            if not country_period_dfs:
                print(f"No data returned for any historical period of {country}")
                continue
            # Ensure timezone alignment
            df = pd.concat(country_period_dfs).sort_index()
            df = TimeseriesResampler.align_timezone(df, self.timezone)

            # Resample if needed
            native_freq = TimeseriesResampler.infer_native_frequency(df)
            if native_freq != target_granularity:
                data_type = self.get_data_type()
                df = TimeseriesResampler.resample(df, target_granularity, data_type)

            # Standardize column names
            df = self._standardize_columns(df)

            # Handle NaNs
            df = DataValidator.handle_nans(df, strategy=nan_strategy)

            # Add country column for long format
            df["country"] = country

            all_country_dfs.append(df)

        if not all_country_dfs:
            # Return empty DataFrame with expected structure
            return pd.DataFrame(columns=["country"])

        # Concatenate all countries (long format)
        result = pd.concat(all_country_dfs, axis=0)

        # Sort by index (timestamp) then country
        result = result.sort_index()

        return result

    def _resolve_historical_codes(self, country: str, start: pd.Timestamp, end: pd.Timestamp) -> list:
        """
        Checks for historical bidding zone changes and returns a list of
        (code, start, end) tuples for the actual sub-queries needed.
        """
        if country not in BIDDING_ZONE_HISTORY:
            # This is a simple, non-evolving country code
            return [(country, start, end)]

        sub_queries = []
        for code, valid_from, valid_to in BIDDING_ZONE_HISTORY[country]:
            # Define the valid period for this historical code
            period_start = valid_from if valid_from is not None else start
            period_end = valid_to if valid_to is not None else end

            # Calculate the overlap between the user's request and the valid period
            overlap_start = max(start, period_start)
            overlap_end = min(end, period_end)

            # If there is a valid, non-empty overlap, add it as a sub-query
            if overlap_start < overlap_end:
                sub_queries.append((code, overlap_start, overlap_end))

        return sub_queries
