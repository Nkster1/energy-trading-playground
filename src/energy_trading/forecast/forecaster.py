import pandas as pd
import polars as pl


class PerfectForecaster:
    """Returns actual prices as the forecast (oracle baseline)."""

    def forecast(self, horizon: int, df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
        if isinstance(df, pd.DataFrame):
            return df.tail(horizon).reset_index(drop=True)
        if isinstance(df, pl.DataFrame):
            return df.tail(horizon).to_pandas().reset_index(drop=True)
        raise TypeError(f"Unsupported DataFrame type: {type(df)}")
