from dataclasses import dataclass

import polars as pl

from energy_trading.data.market_type import MarketType


@dataclass(frozen=True)
class PriceSeries:
    market_type: MarketType
    price_df: pl.DataFrame
    freq: str

    def __post_init__(self):
        for col in ["ds", "price"]:
            if "price" not in self.price_df.columns:
                raise ValueError(f"{col} not in df with cols {self.price_df.columns}")
