"""Local data loading helpers used by examples and legacy tests."""

from pathlib import Path

import pandas as pd


DEFAULT_MARKET_DATA_PARQUET = "data/market/DE_LU_market_data_20150101_20251001.parquet"
DEFAULT_MARKET_DATA_CSV = "data/market/DE_LU_market_data_20150101_20251001.csv"


def load_price_data(path: str | Path | None = None) -> pd.DataFrame:
    """
    Load local DE/LU price data as a pandas DataFrame with `ds` and `price` columns.

    The examples historically used a `load_price_data()` helper. The current data
    snapshot stores prices in the root market-data parquet/CSV file, indexed by
    `timestamp`, so this function normalizes that shape for the optimizer examples.
    """
    data_path = Path(path) if path is not None else _default_data_path()

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".csv":
        df = pd.read_csv(data_path)
    else:
        raise ValueError(f"Unsupported price data file type: {data_path}")

    if "price" not in df.columns:
        raise ValueError(f"Expected a `price` column in {data_path}; found {list(df.columns)}")

    if "timestamp" in df.columns:
        ds = pd.to_datetime(df["timestamp"])
    elif df.index.name == "timestamp":
        ds = pd.to_datetime(df.index)
    elif "ds" in df.columns:
        ds = pd.to_datetime(df["ds"])
    else:
        ds = pd.RangeIndex(len(df), name="ds")

    price_df = pd.DataFrame({"ds": ds, "price": pd.to_numeric(df["price"], errors="coerce")})
    return price_df.dropna(subset=["price"]).reset_index(drop=True)


def _default_data_path() -> Path:
    parquet_path = Path(DEFAULT_MARKET_DATA_PARQUET)
    if parquet_path.exists():
        return parquet_path

    csv_path = Path(DEFAULT_MARKET_DATA_CSV)
    if csv_path.exists():
        return csv_path

    raise FileNotFoundError(
        f"Could not find {DEFAULT_MARKET_DATA_PARQUET} or {DEFAULT_MARKET_DATA_CSV} under data/market/."
    )
