"""
ENTSO-E Raw Data Fetching Example
==================================

Demonstrates how to use the EntsoeRawDataManager to fetch and cache
raw electricity market data from ENTSO-E.

Requirements:
- entsoe-py library: pip install entsoe-py
- ENTSO-E API key: https://transparency.entsoe.eu/
"""

import logging
from pathlib import Path
from energy_trading.data.entsoe_api.entsoe_raw_data_manager import EntsoeRawDataManager

# Configure logging to see progress
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

# ============================================================================
# CONFIGURATION - Modify these constants to customize the data fetch
# ============================================================================

# ENTSO-E API Configuration
# Get from https://transparency.entsoe.eu/
API_KEY = "9e4ea0df-eeea-4117-8227-31afae071a23"
# Geographic Scope
PRIMARY_COUNTRY = "DE_LU"  # Germany-Luxembourg bidding zone
NEIGHBOR_COUNTRIES = ["FR", "NL", "AT", "BE", "DK", "PL", "CZ", "CH"]

# Temporal Scope
START_DATE = "20150101"  # January 1, 2023
END_DATE = "20251001"  # January 31, 2023

# Data Settings
TARGET_GRANULARITY = "H"  # Hourly frequency ('15T' for 15-minute, 'D' for daily)
CACHE_DIR = "~/.energy_trading/cache"
TIMEZONE = "Europe/Berlin"

# ============================================================================


def main():
    # Initialize the manager
    manager = EntsoeRawDataManager(api_key=API_KEY, cache_dir=CACHE_DIR, timezone=TIMEZONE)

    merged_data = manager.fetch_and_merge(
        domains=["generation", "demand", "prices", "capacity"],
        countries=[PRIMARY_COUNTRY],  # Use bidding zone 'DE_LU'
        start=START_DATE,
        end=END_DATE,
        target_granularity=TARGET_GRANULARITY,
        merge_how="outer",
        post_merge_nan_strategy="zero",
        use_cache=True,
    )

    output_file = f"{PRIMARY_COUNTRY}_market_data_{START_DATE}_{END_DATE}.parquet"
    output_file_csv = f"{PRIMARY_COUNTRY}_market_data_{START_DATE}_{END_DATE}.csv"

    merged_data.to_parquet(output_file, compression="gzip")
    merged_data.to_csv(output_file_csv)

    print(f"\nSaved merged dataset to: {output_file}")

    if Path(output_file).exists():
        file_size_mb = Path(output_file).stat().st_size / 1024 / 1024
        print(f"File size parquet: {file_size_mb:.2f} MB")

    if Path(output_file_csv).exists():
        file_size_mb = Path(output_file_csv).stat().st_size / 1024 / 1024
        print(f"File size csv: {file_size_mb:.2f} MB")


if __name__ == "__main__":
    main()
