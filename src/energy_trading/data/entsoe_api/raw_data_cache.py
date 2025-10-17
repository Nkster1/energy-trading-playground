"""
Raw Data Cache Manager
======================

Handles efficient storage and retrieval of raw ENTSO-E API query results using
chunk-based Parquet files with metadata tracking for incremental updates.

Uses monthly chunks to enable efficient incremental updates without
rewriting large files.
"""

import json
import logging
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd
from dateutil.relativedelta import relativedelta

logger = logging.getLogger(__name__)


class CacheMetadata:
    """
    Manages metadata for cached queries using chunk-based tracking.

    Metadata structure:
    {
        "query_id_country": {
            "query_id": str,
            "country": str,
            "cached_chunks": ["2022-01", "2022-02", ...],  # YYYY-MM format
            "last_updated": str (ISO format)
        }
    }
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.metadata_file = cache_dir / "cache_metadata.json"
        self._metadata = self._load_metadata()

    def _load_metadata(self) -> dict:
        """Load metadata from disk."""
        if self.metadata_file.exists():
            with open(self.metadata_file) as f:
                return json.load(f)
        return {}

    def _save_metadata(self):
        """Save metadata to disk."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_file, "w") as f:
            json.dump(self._metadata, f, indent=2)

    def get_cached_chunks(self, query_id: str, country: str) -> set[str]:
        """
        Get set of cached chunk identifiers (YYYY-MM format).

        Args:
            query_id: Identifier for the query type
            country: Country code

        Returns:
            Set of chunk identifiers (e.g., {"2022-01", "2022-02"})
        """
        key = f"{query_id}_{country}"
        if key in self._metadata:
            return set(self._metadata[key].get("cached_chunks", []))
        return set()

    def add_chunks(self, query_id: str, country: str, chunks: list[str]):
        """
        Add chunks to metadata.

        Args:
            query_id: Identifier for the query type
            country: Country code
            chunks: List of chunk identifiers (YYYY-MM format)
        """
        key = f"{query_id}_{country}"

        if key not in self._metadata:
            self._metadata[key] = {"query_id": query_id, "country": country, "cached_chunks": []}

        existing_chunks = set(self._metadata[key].get("cached_chunks", []))
        existing_chunks.update(chunks)

        self._metadata[key]["cached_chunks"] = sorted(list(existing_chunks))
        self._metadata[key]["last_updated"] = datetime.now().isoformat()

        self._save_metadata()

    def remove_chunk(self, query_id: str, country: str, chunk: str):
        """Remove a specific chunk from metadata."""
        key = f"{query_id}_{country}"
        if key in self._metadata:
            chunks = self._metadata[key].get("cached_chunks", [])
            if chunk in chunks:
                chunks.remove(chunk)
                self._metadata[key]["cached_chunks"] = chunks
                self._save_metadata()

    def list_all(self) -> list[dict]:
        """List all cached queries with their chunks."""
        return list(self._metadata.values())

    def remove(self, query_id: str, country: str):
        """Remove metadata entry."""
        key = f"{query_id}_{country}"
        if key in self._metadata:
            del self._metadata[key]
            self._save_metadata()


class RawDataCache:
    """
    Manages caching of raw ENTSO-E API query results using chunk-based Parquet files.

    Directory structure:
        cache_dir/
        ├── generation/
        │   ├── DE/
        │   │   ├── 2022-01.parquet
        │   │   ├── 2022-02.parquet
        │   │   └── 2022-03.parquet
        │   └── FR/
        │       └── 2022-01.parquet
        ├── demand/
        │   └── DE/
        │       └── 2022-01.parquet
        ├── prices/
        │   └── DE_LU/
        │       └── 2022-01.parquet
        └── cache_metadata.json

    Each file contains one month of data, enabling efficient incremental updates.
    """

    def __init__(self, cache_dir: str = "~/.energy_trading/cache"):
        """
        Initialize the raw data cache.

        Args:
            cache_dir: Directory for cache storage (default: ~/.energy_trading/cache)
        """
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = CacheMetadata(self.cache_dir)

    def _get_chunk_path(self, query_id: str, country: str, chunk: str) -> Path:
        """
        Get the file path for a specific chunk.

        Args:
            query_id: Identifier for the query type
            country: Country code
            chunk: Chunk identifier (YYYY-MM format)

        Returns:
            Path to chunk file
        """
        query_dir = self.cache_dir / query_id / country
        query_dir.mkdir(parents=True, exist_ok=True)
        return query_dir / f"{chunk}.parquet"

    @staticmethod
    def _get_chunk_id(date: pd.Timestamp) -> str:
        """
        Get chunk identifier for a date.

        Args:
            date: Timestamp

        Returns:
            Chunk identifier (YYYY-MM format)
        """
        return date.strftime("%Y-%m")

    def _get_required_chunks(self, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
        """
        Get list of chunk identifiers needed to cover date range.

        Args:
            start: Start of date range
            end: End of date range

        Returns:
            List of chunk identifiers (YYYY-MM format) in chronological order
        """
        chunks = []
        current = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end_month = end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

        while current <= end_month:
            chunks.append(self._get_chunk_id(current))
            current = current + relativedelta(months=1)

        return chunks

    def _get_missing_chunks(self, required_chunks: list[str], cached_chunks: set[str]) -> list[str]:
        """
        Identify chunks that need to be fetched.

        Args:
            required_chunks: List of chunks needed
            cached_chunks: Set of chunks already cached

        Returns:
            List of missing chunk identifiers
        """
        return [chunk for chunk in required_chunks if chunk not in cached_chunks]

    def _get_chunk_date_range(self, chunk: str, tz: str | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Get the date range for a chunk.

        Args:
            chunk: Chunk identifier (YYYY-MM format)
            tz: Timezone for timestamps (if None, returns naive timestamps)

        Returns:
            Tuple of (start_date, end_date) for the chunk
        """
        year, month = map(int, chunk.split("-"))
        start = pd.Timestamp(year=year, month=month, day=1, tz=tz)
        end = start + relativedelta(months=1) - pd.Timedelta(seconds=1)
        return start, end

    def _load_chunk(self, query_id: str, country: str, chunk: str) -> pd.DataFrame | None:
        """
        Load a single chunk from disk.

        Args:
            query_id: Identifier for the query type
            country: Country code
            chunk: Chunk identifier (YYYY-MM format)

        Returns:
            DataFrame or None if chunk doesn't exist
        """
        chunk_path = self._get_chunk_path(query_id, country, chunk)

        if not chunk_path.exists():
            return None

        try:
            return pd.read_parquet(chunk_path)
        except Exception as e:
            warnings.warn(f"Failed to read chunk {chunk_path}: {e}")
            return None

    def _save_chunk(self, query_id: str, country: str, chunk: str, df: pd.DataFrame):
        """
        Save a single chunk to disk.

        Args:
            query_id: Identifier for the query type
            country: Country code
            chunk: Chunk identifier (YYYY-MM format)
            df: DataFrame to save
        """
        if len(df) == 0:
            warnings.warn(f"Empty DataFrame for chunk {chunk}, skipping")
            return

        chunk_path = self._get_chunk_path(query_id, country, chunk)

        # Sort by index and remove duplicates
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        # Save to parquet
        df.to_parquet(chunk_path, compression="gzip")

    def get_cached_data(
        self, query_id: str, country: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame | None:
        """
        Retrieve cached data for the specified range.

        Args:
            query_id: Identifier for the query type
            country: Country code
            start: Start of date range
            end: End of date range

        Returns:
            DataFrame with cached data or None if not fully available
        """
        required_chunks = self._get_required_chunks(start, end)
        cached_chunks = self.metadata.get_cached_chunks(query_id, country)
        missing = self._get_missing_chunks(required_chunks, cached_chunks)

        if missing:
            # Not fully cached
            return None

        # Load all required chunks
        dfs = []
        for chunk in required_chunks:
            chunk_df = self._load_chunk(query_id, country, chunk)
            if chunk_df is not None:
                dfs.append(chunk_df)

        if not dfs:
            return None

        # Combine chunks
        combined = pd.concat(dfs).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]

        # Filter to requested range
        mask = (combined.index >= start) & (combined.index <= end)
        return combined[mask]

    def save_to_cache(self, query_id: str, country: str, df: pd.DataFrame):
        """
        Save data to cache, automatically splitting into chunks.

        Args:
            query_id: Identifier for the query type
            country: Country code
            df: DataFrame to cache (must have DatetimeIndex)
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have DatetimeIndex for caching")

        if len(df) == 0:
            warnings.warn(f"Empty DataFrame for {query_id}_{country}, skipping cache")
            return

        # Group by month and save each chunk
        df = df.sort_index()
        df["_chunk"] = df.index.to_series().apply(self._get_chunk_id)

        saved_chunks = []
        for chunk, chunk_df in df.groupby("_chunk"):
            chunk_df = chunk_df.drop(columns=["_chunk"])
            self._save_chunk(query_id, country, chunk, chunk_df)
            saved_chunks.append(chunk)

        # Update metadata
        self.metadata.add_chunks(query_id, country, saved_chunks)

    def get_or_fetch(
        self,
        query_id: str,
        country: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        fetch_func: Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame],
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Get data from cache or fetch if not available. Supports incremental updates.

        Args:
            query_id: Identifier for the query type
            country: Country code
            start: Start of date range
            end: End of date range
            fetch_func: Function to fetch data: (start, end) -> DataFrame
            force_refresh: If True, ignore cache and fetch fresh data

        Returns:
            DataFrame with requested data

        Raises:
            Exception: If API fetch fails
        """
        if force_refresh:
            # Fetch fresh data for entire range
            print(f"Force refresh: fetching {query_id}_{country} from {start} to {end}")
            df = fetch_func(start, end)
            self.save_to_cache(query_id, country, df)
            return df

        # Determine which chunks are needed
        required_chunks = self._get_required_chunks(start, end)
        cached_chunks = self.metadata.get_cached_chunks(query_id, country)
        missing_chunks = self._get_missing_chunks(required_chunks, cached_chunks)

        if not missing_chunks:
            # Fully cached
            print(f"Cache hit for {query_id}_{country}")
            return self.get_cached_data(query_id, country, start, end)

        # Fetch missing chunks
        print(f"Partial cache for {query_id}_{country}: {len(missing_chunks)}/{len(required_chunks)} chunks missing")

        # Get timezone from start timestamp
        tz = start.tz if hasattr(start, "tz") else None

        for chunk in missing_chunks:
            chunk_start, chunk_end = self._get_chunk_date_range(chunk, tz=tz)

            # Ensure we respect the user's requested range
            fetch_start = max(chunk_start, start)
            fetch_end = min(chunk_end, end)

            # Handle case where start and end are the same timestamp
            # ENTSO-E API requires a time range, so extend to end of day
            if fetch_start == fetch_end:
                fetch_end = fetch_start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
                # Ensure we don't exceed chunk boundaries
                fetch_end = min(fetch_end, chunk_end)

            print(f"  Fetching chunk {chunk}: {fetch_start.date()} to {fetch_end.date()}")

            try:
                chunk_data = fetch_func(fetch_start, fetch_end)
                if not isinstance(chunk_data.index, pd.DatetimeIndex):
                    logger.error(f"fetch_func for {query_id}_{country} did not return a DataFrame with DatetimeIndex.")
                    continue
                if not chunk_data.empty:
                    self._save_chunk(query_id, country, chunk, chunk_data)
                    self.metadata.add_chunks(query_id, country, [chunk])
                else:
                    logger.warning(f"No data returned from fetch_func for chunk {chunk} of {query_id}_{country}.")
            except Exception as e:
                logger.error(f"Failed to fetch chunk {chunk} for {query_id}_{country}: {e}")
                # Continue to next chunk instead of raising

        # Load all required chunks (now all should be available)
        return self.get_cached_data(query_id, country, start, end)

    def clear_cache(self, query_id: str | None = None, country: str | None = None):
        """
        Clear cache files.

        Args:
            query_id: If specified, clear only this query type
            country: If specified, clear only this country
        """
        if query_id is None:
            # Clear everything
            import shutil

            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.metadata = CacheMetadata(self.cache_dir)
            print("Cleared entire cache")
        elif country is None:
            # Clear all countries for this query
            query_dir = self.cache_dir / query_id
            if query_dir.exists():
                import shutil

                shutil.rmtree(query_dir)
            print(f"Cleared cache for {query_id}")
            # Remove from metadata
            for key in list(self.metadata._metadata.keys()):
                if key.startswith(f"{query_id}_"):
                    del self.metadata._metadata[key]
            self.metadata._save_metadata()
        else:
            # Clear specific query + country
            country_dir = self.cache_dir / query_id / country
            if country_dir.exists():
                import shutil

                shutil.rmtree(country_dir)
            self.metadata.remove(query_id, country)
            print(f"Cleared cache for {query_id}_{country}")

    def get_inventory(self) -> pd.DataFrame:
        """
        Get inventory of all cached data.

        Returns:
            DataFrame with columns: query_id, country, chunk_count, chunks, last_updated
        """
        all_meta = self.metadata.list_all()

        if not all_meta:
            return pd.DataFrame(columns=["query_id", "country", "chunk_count", "date_range", "last_updated"])

        # Enhance with computed fields
        for meta in all_meta:
            chunks = meta.get("cached_chunks", [])
            meta["chunk_count"] = len(chunks)

            if chunks:
                # Compute date range from chunks
                min_chunk = min(chunks)
                max_chunk = max(chunks)
                start, _ = self._get_chunk_date_range(min_chunk)
                _, end = self._get_chunk_date_range(max_chunk)
                meta["date_range"] = f"{start.date()} to {end.date()}"
            else:
                meta["date_range"] = "No data"

        return pd.DataFrame(all_meta)
