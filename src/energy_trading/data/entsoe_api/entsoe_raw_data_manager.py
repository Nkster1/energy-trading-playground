"""
ENTSO-E Raw Data Manager
========================

Main orchestrator for fetching, caching, and managing raw ENTSO-E data.
"""

import logging
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

from energy_trading.data.entsoe_api.dataset_builder import DatasetBuilder
from energy_trading.data.entsoe_api.entsoe_datasets import (
    CapacityDataset,
    DemandDataset,
    GenerationDataset,
    PriceDataset,
)
from energy_trading.data.entsoe_api.raw_data_cache import RawDataCache
from energy_trading.data.entsoe_api.timeseries_utils import DataValidator

logger = logging.getLogger(__name__)


class EntsoeRawDataManager:
    """
    Main interface for fetching and managing raw ENTSO-E data.

    Provides:
    - Easy access to different dataset types (generation, demand, prices, capacity)
    - Automatic caching with incremental updates
    - Dataset merging capabilities
    - Cache management utilities

    Example:
        manager = EntsoeRawDataManager(api_key="your_key")

        # Fetch generation data for Germany
        gen_data = manager.generation.get_dataset(
            countries=['DE'],
            start='20220101',
            end='20231231'
        )

        # Fetch and merge multiple datasets
        all_data = manager.fetch_all(
            domains=['generation', 'demand', 'prices'],
            countries=['DE'],
            start='20220101',
            end='20231231'
        )
    """

    def __init__(self, api_key: str, cache_dir: str = "~/.energy_trading/cache", timezone: str = "Europe/Berlin"):
        """
        Initialize the ENTSO-E Raw Data Manager.

        Args:
            api_key: ENTSO-E API key (get from https://transparency.entsoe.eu)
            cache_dir: Directory for cache storage
            timezone: Default timezone for data
        """
        # Initialize API client
        self.client = EntsoePandasClient(api_key=api_key)

        # Initialize cache
        self.cache = RawDataCache(cache_dir=cache_dir)

        # Store timezone
        self.timezone = timezone

        # Initialize dataset builder
        self.builder = DatasetBuilder()

        # Lazy-loaded dataset modules (instantiated on first access)
        self._generation = None
        self._demand = None
        self._prices = None
        self._capacity = None

        # Dataset registry for programmatic access
        self._dataset_registry = {
            "generation": "generation",
            "demand": "demand",
            "prices": "prices",
            "capacity": "capacity",
        }

    @property
    def generation(self) -> GenerationDataset:
        """Lazy-loaded GenerationDataset instance."""
        if self._generation is None:
            self._generation = GenerationDataset(self.client, self.cache, self.timezone)
        return self._generation

    @property
    def demand(self) -> DemandDataset:
        """Lazy-loaded DemandDataset instance."""
        if self._demand is None:
            self._demand = DemandDataset(self.client, self.cache, self.timezone)
        return self._demand

    @property
    def prices(self) -> PriceDataset:
        """Lazy-loaded PriceDataset instance."""
        if self._prices is None:
            self._prices = PriceDataset(self.client, self.cache, self.timezone)
        return self._prices

    @property
    def capacity(self) -> CapacityDataset:
        """Lazy-loaded CapacityDataset instance."""
        if self._capacity is None:
            self._capacity = CapacityDataset(self.client, self.cache, self.timezone)
        return self._capacity

    def _get_dataset_module(self, domain: str):
        """Get dataset module by name."""
        if domain == "generation":
            return self.generation
        if domain == "demand":
            return self.demand
        if domain == "prices":
            return self.prices
        if domain == "capacity":
            return self.capacity
        raise ValueError(f"Unknown domain: {domain}")

    def fetch_all(
        self,
        domains: list[str],
        countries: list[str],
        start: str,
        end: str,
        target_granularity: str = "H",
        use_cache: bool = True,
        nan_strategy: str = "zero",
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch multiple datasets at once.

        Args:
            domains: List of dataset types ('generation', 'demand', 'prices', 'capacity')
            countries: List of country codes
            start: Start date (YYYYMMDD or ISO string)
            end: End date (YYYYMMDD or ISO string)
            target_granularity: Target frequency ('15T', 'H', 'D')
            use_cache: Whether to use cached data
            nan_strategy: Strategy for handling NaNs within each dataset

        Returns:
            Dictionary of {domain: DataFrame}

        Example:
            data = manager.fetch_all(
                domains=['generation', 'demand'],
                countries=['DE', 'FR'],
                start='20220101',
                end='20221231'
            )
            # Returns: {'generation': df1, 'demand': df2}
        """
        results = {}

        for domain in domains:
            if domain not in self._dataset_registry:
                logger.warning(f"Unknown domain '{domain}', skipping")
                continue

            dataset_module = self._get_dataset_module(domain)

            logger.info(f"Fetching {domain} data for {countries}...")
            df = dataset_module.get_dataset(
                countries=countries,
                start=start,
                end=end,
                target_granularity=target_granularity,
                use_cache=use_cache,
                nan_strategy=nan_strategy,
            )

            results[domain] = df

        return results

    def fetch_and_merge(
        self,
        domains: list[str],
        countries: list[str],
        start: str,
        end: str,
        target_granularity: str = "H",
        merge_how: str = "outer",
        use_cache: bool = True,
        nan_strategy: str = "zero",
        post_merge_nan_strategy: str | None = "zero",
    ) -> pd.DataFrame:
        """
        Fetch multiple datasets and merge them into a single DataFrame.

        Note: Even with nan_strategy applied to individual datasets, merging with
        'outer' join will introduce new NaNs. Use post_merge_nan_strategy to handle these.

        Args:
            domains: List of dataset types
            countries: List of country codes
            start: Start date
            end: End date
            target_granularity: Target frequency
            merge_how: Merge strategy ('inner' or 'outer')
            use_cache: Whether to use cached data
            nan_strategy: Strategy for handling NaNs within each dataset before merge
            post_merge_nan_strategy: Strategy for handling NaNs after merge
                                    (None to skip, or 'zero', 'interpolate', etc.)

        Returns:
            Merged DataFrame with all requested data

        Example:
            merged_df = manager.fetch_and_merge(
                domains=['generation', 'demand', 'prices'],
                countries=['DE'],
                start='20220101',
                end='20221231'
            )
        """
        # Fetch all datasets
        datasets = self.fetch_all(
            domains=domains,
            countries=countries,
            start=start,
            end=end,
            target_granularity=target_granularity,
            use_cache=use_cache,
            nan_strategy=nan_strategy,
        )

        # Merge
        logger.info(f"Merging {len(datasets)} datasets using '{merge_how}' join...")
        merged = self.builder.merge(datasets, how=merge_how)

        # Handle NaNs introduced by merge (especially with outer join)
        if post_merge_nan_strategy:
            logger.info(f"Applying post-merge NaN strategy: '{post_merge_nan_strategy}'...")
            merged = DataValidator.handle_nans(merged, strategy=post_merge_nan_strategy)

        logger.info(f"Merged dataset shape: {merged.shape}")
        return merged

    def get_cache_inventory(self) -> pd.DataFrame:
        """
        Get inventory of all cached data.

        Returns:
            DataFrame with cache information:
                - query_id: Type of data (generation, demand, etc.)
                - country: Country code
                - chunk_count: Number of monthly chunks cached
                - date_range: Coverage range
                - last_updated: When cache was last updated
        """
        return self.cache.get_inventory()

    def clear_cache(self, query_id: str | None = None, country: str | None = None):
        """
        Clear cache files.

        Args:
            query_id: If specified, clear only this dataset type
            country: If specified, clear only this country

        Examples:
            # Clear all cache
            manager.clear_cache()

            # Clear all generation data
            manager.clear_cache(query_id='generation')

            # Clear German generation data only
            manager.clear_cache(query_id='generation', country='DE')
        """
        self.cache.clear_cache(query_id=query_id, country=country)

    def available_domains(self) -> list[str]:
        """Get list of available dataset types."""
        return list(self._dataset_registry.keys())

    def get_cache_path(self) -> Path:
        """Get the cache directory path."""
        return self.cache.cache_dir
