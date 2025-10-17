"""
Energy Trading Data Module
===========================

Provides tools for fetching, caching, and managing raw electricity market data
from the ENTSO-E Transparency Platform.

Main Components:
- EntsoeRawDataManager: Main interface for data fetching and management
- Individual dataset modules: GenerationDataset, DemandDataset, PriceDataset, CapacityDataset
- RawDataCache: Efficient chunk-based caching system
- DatasetBuilder: Merges multiple datasets
- Utilities: TimeseriesResampler, DataValidator

Quick Start:
    from energy_trading.data import EntsoeRawDataManager

    manager = EntsoeRawDataManager(api_key="your_key")

    # Fetch generation data
    gen_data = manager.generation.get_dataset(
        countries=['DE'],
        start='20230101',
        end='20231231'
    )

    # Fetch and merge multiple datasets
    merged = manager.fetch_and_merge(
        domains=['generation', 'demand', 'prices'],
        countries=['DE'],
        start='20230101',
        end='20231231'
    )
"""

from energy_trading.data.entsoe_api.dataset_builder import DatasetBuilder
from energy_trading.data.entsoe_api.entsoe_datasets import (
    CapacityDataset,
    DemandDataset,
    GenerationDataset,
    PriceDataset,
)
from energy_trading.data.entsoe_api.entsoe_raw_data_manager import EntsoeRawDataManager
from energy_trading.data.entsoe_api.raw_data_cache import RawDataCache
from energy_trading.data.entsoe_api.timeseries_utils import DataValidator, TimeseriesResampler

__all__ = [
    "CapacityDataset",
    "DataValidator",
    "DatasetBuilder",
    "DemandDataset",
    "EntsoeRawDataManager",
    "GenerationDataset",
    "PriceDataset",
    "RawDataCache",
    "TimeseriesResampler",
]
