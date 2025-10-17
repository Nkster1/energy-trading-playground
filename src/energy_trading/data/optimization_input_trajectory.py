from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class OptimizationInputTrajectory:
    """
    A single deterministic price trajectory for optimization.
    This is the stable interface between forecasting and optimization.

    NOTE: Keep this class structure unchanged - it serves as the
    common interface.
    """

    forecast_df: pl.DataFrame  # Must have columns: ds, {quantity_name}
    freq: str
    quantity_name: str  # e.g., "price"

    def __post_init__(self):
        # Check DateTimeIndex and freq
        for col in ["ds", self.quantity_name]:
            if col not in self.forecast_df.columns:
                raise ValueError(f"Missing col {col}")

    def __len__(self) -> int:
        return len(self.forecast_df)


# Backwards compatibility alias
ForecastOutput = OptimizationInputTrajectory
