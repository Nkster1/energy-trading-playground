"""
Shared domain types. No imports from within this package.
Every layer imports from here; nothing here imports upward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatterySpec:
    """Static specifications for a battery asset."""

    name: str = "battery"
    capacity_mwh: float = 100.0
    initial_soc_mwh: float = 25.0
    max_charge_power_mw: float = 20.0
    max_discharge_power_mw: float = 20.0
    eff_charge: float = 0.96
    eff_discharge: float = 0.96
    min_soc_mwh: float = 10.0
    max_soc_mwh: float = 90.0
    degradation_cost_per_mwh: float | None = None
    max_cycles_per_day: int | None = None

    def __post_init__(self) -> None:
        if not (0 < self.eff_charge <= 1) or not (0 < self.eff_discharge <= 1):
            raise ValueError("Efficiencies must be between 0 and 1")
        if self.min_soc_mwh < 0 or self.max_soc_mwh > self.capacity_mwh:
            raise ValueError("min_soc must be >=0 and max_soc <= capacity")
        if self.max_charge_power_mw <= 0 or self.max_discharge_power_mw <= 0:
            raise ValueError("Power ratings must be positive")
        if self.degradation_cost_per_mwh is not None and self.degradation_cost_per_mwh < 0:
            raise ValueError("degradation_cost_per_mwh cannot be negative")
        if self.max_cycles_per_day is not None and self.max_cycles_per_day < 0:
            raise ValueError("max_cycles_per_day cannot be negative")


@dataclass(frozen=True)
class PriceTrajectory:
    """Single deterministic price series at the forecast→optimizer boundary."""

    ds: np.ndarray     # datetime64[ns], sorted, shape (H,)
    prices: np.ndarray  # float64, EUR/MWh, shape (H,)
    freq: str

    def __post_init__(self) -> None:
        if self.ds.shape != self.prices.shape:
            raise ValueError("ds and prices must have the same length")


@dataclass(frozen=True)
class OptimizationInput:
    """One or more price trajectories — the handoff from forecast to optimizer.

    Single trajectory = deterministic dispatch.
    Multiple trajectories = stochastic dispatch (one scenario each).
    """

    trajectories: list[PriceTrajectory]
    quantity_name: str = "price"

    def __post_init__(self) -> None:
        if not self.trajectories:
            raise ValueError("OptimizationInput requires at least one trajectory")

    @property
    def n_scenarios(self) -> int:
        return len(self.trajectories)

    @property
    def n_hours(self) -> int:
        return len(self.trajectories[0].ds)
