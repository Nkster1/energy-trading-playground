import abc

import pandas as pd
import polars as pl

from energy_trading.data.optimization_input_trajectory import OptimizationInputTrajectory


class IForecaster(abc.ABC):
    @abc.abstractmethod
    def forecast(
        self, horizon: int, df: pd.DataFrame | pl.DataFrame, *args, **kwargs
    ) -> OptimizationInputTrajectory: ...


class PerfectForecaster(IForecaster):
    def forecast(self, horizon: int, df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame:
        # Handle both pandas and polars DataFrames
        if isinstance(df, pd.DataFrame):
            return df.tail(horizon).reset_index(drop=True)
        if isinstance(df, pl.DataFrame):
            return df.tail(horizon).to_pandas().with_row_index().drop("index", axis=1)
        raise TypeError(f"Unsupported DataFrame type: {type(df)}")
