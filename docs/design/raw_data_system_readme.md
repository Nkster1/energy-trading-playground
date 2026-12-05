# ENTSO-E Raw Data Management System

A robust, efficient system for fetching, caching, and managing raw electricity market data from the ENTSO-E Transparency Platform API.

## Overview

This system provides:
- **Chunk-based caching** for efficient incremental updates
- **Multi-country support** with long-format data structure
- **Flexible granularity handling** (15-minute, hourly, daily)
- **Dataset merging** capabilities
- **Extensible architecture** for adding new data types

## Architecture

### Core Components

```
EntsoeRawDataManager (Orchestrator)
├── RawDataCache (Storage Layer)
│   ├── Parquet chunk-based storage (monthly chunks)
│   └── Metadata tracking for gap detection
│
├── Dataset Modules (Data Fetching Layer)
│   ├── GenerationDataset
│   ├── DemandDataset
│   ├── PriceDataset
│   └── CapacityDataset
│
├── DatasetBuilder (Merging Layer)
│   └── Efficient pd.concat-based merging
│
└── Utilities
    ├── TimeseriesResampler (Granularity conversion)
    └── DataValidator (NaN handling, quality checks)
```

### Design Principles

1. **Separation of raw data fetching and feature engineering**
   - This system handles only raw data retrieval
   - Feature engineering is a separate downstream step

2. **Chunk-based caching for efficiency**
   - Data stored in monthly Parquet files
   - Avoids read-modify-write cycles on large files
   - Enables true incremental updates

3. **Long-format data structure**
   - (timestamp, country) as composite key
   - Facilitates multi-country analysis
   - Standardized column names across datasets

4. **Extensibility**
   - Easy to add new dataset types via inheritance
   - Common interface via `BaseDataset`

## Installation

### Requirements

```bash
pip install pandas numpy entsoe-py pyarrow python-dateutil
```

### Get ENTSO-E API Key

1. Register at [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
2. Generate an API key in your account settings

## Usage

### Quick Start

```python
from energy_trading.data import EntsoeRawDataManager

# Initialize manager
manager = EntsoeRawDataManager(api_key="your_api_key")

# Fetch generation data for Germany
gen_data = manager.generation.get_dataset(
    countries=['DE'],
    start='20230101',
    end='20231231',
    target_granularity='H'  # Hourly
)

# Fetch and merge multiple datasets
merged = manager.fetch_and_merge(
    domains=['generation', 'demand', 'prices'],
    countries=['DE'],
    start='20230101',
    end='20231231'
)
```

### Available Datasets

| Dataset | Data Type | Columns | Native Frequency |
|---------|-----------|---------|------------------|
| `generation` | Actual generation by technology | `gen_solar`, `gen_wind_offshore`, `gen_fossil_gas`, etc. | 15min |
| `demand` | Actual electricity load | `demand` | 15min |
| `prices` | Day-ahead prices | `price` (EUR/MWh) | Hourly |
| `capacity` | Installed capacity | `cap_solar`, `cap_wind_offshore`, etc. | Annual |

### Fetching Individual Datasets

```python
# Generation data
gen = manager.generation.get_dataset(
    countries=['DE', 'FR'],
    start='20230101',
    end='20231231',
    target_granularity='H'
)

# Price data (multiple bidding zones)
prices = manager.prices.get_dataset(
    countries=['DE_LU', 'FR', 'NL'],
    start='20230101',
    end='20231231'
)

# Capacity data (needs forward-filling for sparse data)
capacity = manager.capacity.get_dataset(
    countries=['DE'],
    start='20230101',
    end='20231231',
    target_granularity='H'
)

# Forward-fill sparse capacity data
capacity_cols = [col for col in capacity.columns if col != 'country']
capacity[capacity_cols] = capacity[capacity_cols].ffill()
```

### Merging Datasets

```python
# Option 1: Fetch and merge in one call
merged = manager.fetch_and_merge(
    domains=['generation', 'demand', 'prices', 'capacity'],
    countries=['DE'],
    start='20230101',
    end='20231231',
    merge_how='outer',  # or 'inner'
    post_merge_nan_strategy='zero'  # Handle NaNs from merge
)

# Option 2: Fetch separately, then merge
datasets = manager.fetch_all(
    domains=['generation', 'demand'],
    countries=['DE', 'FR'],
    start='20230101',
    end='20231231'
)

merged = manager.builder.merge(datasets, how='outer')
```

### Incremental Cache Updates

The system automatically detects gaps and fetches only missing data:

```python
# First fetch: caches Jan-Mar 2023
data1 = manager.demand.get_dataset(
    countries=['DE'],
    start='20230101',
    end='20230331'
)

# Second fetch: only fetches Apr-Jun 2023 (Jan-Mar from cache)
data2 = manager.demand.get_dataset(
    countries=['DE'],
    start='20230101',
    end='20230630'
)
```

### Cache Management

```python
# View cache inventory
inventory = manager.get_cache_inventory()
print(inventory)

# Clear all cache
manager.clear_cache()

# Clear specific dataset type
manager.clear_cache(query_id='generation')

# Clear specific country
manager.clear_cache(query_id='generation', country='DE')

# Get cache location
print(manager.get_cache_path())
```

### NaN Handling Strategies

```python
# Different strategies for handling missing values
data = manager.demand.get_dataset(
    countries=['DE'],
    start='20230101',
    end='20231231',
    nan_strategy='zero'  # Options: 'zero', 'interpolate', 'ffill', 'bfill', 'drop'
)
```

### Data Quality Checks

```python
from energy_trading.data import DataValidator

# Generate quality report
report = DataValidator.get_quality_report(merged_data)
print(report)

# Validate index properties
validation = DataValidator.validate_index(merged_data, expected_freq='H')
print(validation)

# Detect outliers
data_with_flags = DataValidator.detect_outliers(
    data,
    method='iqr',  # or 'zscore'
    threshold=3.0,
    flag_only=True  # Add flag columns instead of removing
)
```

## Data Structure

### Long Format (Multi-Country)

```python
timestamp            country  demand    gen_solar  gen_wind_offshore  ...
2023-01-01 00:00:00  DE       45000.0  0.0        5000.0            ...
2023-01-01 00:00:00  FR       52000.0  0.0        3000.0            ...
2023-01-01 01:00:00  DE       43000.0  0.0        4800.0            ...
2023-01-01 01:00:00  FR       50000.0  0.0        2900.0            ...
```

### Column Naming Convention

- Generation: `gen_{technology}` (e.g., `gen_solar`, `gen_wind_offshore`)
- Demand: `demand`
- Prices: `price`
- Capacity: `cap_{technology}` (e.g., `cap_solar`, `cap_wind_offshore`)

## Cache Structure

```
~/.energy_trading/cache/
├── generation/
│   ├── DE/
│   │   ├── 2023-01.parquet
│   │   ├── 2023-02.parquet
│   │   └── 2023-03.parquet
│   └── FR/
│       └── 2023-01.parquet
├── demand/
│   └── DE/
│       └── 2023-01.parquet
├── prices/
│   └── DE_LU/
│       └── 2023-01.parquet
└── cache_metadata.json
```

## Extending the System

### Adding a New Dataset Type

1. Create a new class inheriting from `BaseDataset`:

```python
from energy_trading.data.base_dataset import BaseDataset
import pandas as pd

class CrossBorderFlowDataset(BaseDataset):
    def get_data_type(self) -> str:
        return 'flows'

    def fetch_raw(self, country: str, start: pd.Timestamp,
                 end: pd.Timestamp) -> pd.DataFrame:
        # Implement API call
        df = self.client.query_crossborder_flows(
            country, ..., start=start, end=end
        )
        return df

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        # Standardize column names
        return df.rename(columns={'Flow': 'flow'})
```

2. Register in `EntsoeRawDataManager`:

```python
# In entsoe_raw_data_manager.py
self._crossborder = None

@property
def crossborder(self) -> CrossBorderFlowDataset:
    if self._crossborder is None:
        self._crossborder = CrossBorderFlowDataset(...)
    return self._crossborder
```

## Performance Considerations

### Chunk Size

- Monthly chunks balance between:
  - Too small: Many files, metadata overhead
  - Too large: Inefficient updates

### Memory Usage

- Datasets are loaded into memory for processing
- For very large datasets (>10GB), consider:
  - Processing in smaller time windows
  - Using Dask for out-of-core computation

### API Rate Limits

- ENTSO-E API has rate limits
- The system doesn't implement retry logic (fails fast)
- Consider adding exponential backoff for production use

## Troubleshooting

### Common Issues

1. **Empty DataFrames returned**
   - Check country code format (e.g., 'DE' vs 'DE_LU')
   - Verify data availability for the requested period
   - Some data types may not be available for all countries

2. **Timezone issues**
   - All data is converted to `Europe/Berlin` by default
   - Ensure input dates are interpreted correctly
   - Use ISO format strings for clarity: `'2023-01-01T00:00:00'`

3. **Many NaNs after merge**
   - Use `post_merge_nan_strategy` parameter
   - Or apply post-processing with `DataValidator.handle_nans()`

4. **Capacity data mostly NaN**
   - Capacity data is sparse (annual updates)
   - Always apply `.ffill()` to create continuous series

### Logging

Enable logging to see detailed progress:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
```

## Best Practices

1. **Always use caching for production**
   - Set `use_cache=True` (default)
   - Dramatically reduces API calls and improves performance

2. **Handle sparse capacity data**
   - Always forward-fill capacity after fetching
   - Capacity changes infrequently (annual updates)

3. **Choose appropriate merge strategy**
   - `'outer'`: Keep all timestamps (may introduce NaNs)
   - `'inner'`: Keep only common timestamps (loses data)

4. **Post-merge NaN handling**
   - Always specify `post_merge_nan_strategy` when using `'outer'` join
   - Consider domain-specific strategies (zeros for capacity, interpolation for prices)

5. **Country codes**
   - Use correct bidding zone codes (e.g., `'DE_LU'` for Germany-Luxembourg)
   - Check [ENTSO-E documentation](https://transparency.entsoe.eu/) for valid codes

## Future Enhancements

Potential improvements for production use:

1. **Retry logic** for API failures with exponential backoff
2. **Parallel fetching** for multiple countries/domains
3. **Data validation** on fetch (e.g., detect unrealistic values)
4. **SQLite backend** option for transactional consistency
5. **Dask integration** for out-of-core computation
6. **Monitoring and alerting** for data quality issues

## References

- [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
- [entsoe-py Documentation](https://github.com/EnergieID/entsoe-py)
- [ENTSO-E API Guide](https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html)
