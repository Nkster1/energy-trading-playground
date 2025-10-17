from dataclasses import dataclass


@dataclass(frozen=True)
class BatterySpec:
    """
    Static specifications for a battery asset.
    """

    name: str = "Tesla_Megapack_2XL_2hr"  # e.g. "Tesla_Megapack_2XL_2hr"
    capacity_mwh: float = 100  # total usable capacity
    initial_soc_mwh: float = 25
    max_charge_power_mw: float = 20
    max_discharge_power_mw: float = 20
    eff_charge: float = 0.96  # e.g. 0.96
    eff_discharge: float = 0.96  # e.g. 0.96  (round-trip = eff_charge * eff_discharge)
    min_soc_mwh: float = 10  # e.g. 0.0 or 0.1 *capacity_mwh
    max_soc_mwh: float = 90  # typically = capacity_mwh or slightly less
    degradation_cost_per_mwh: float | None = None  # €/MWh cycled
    max_cycles_per_day: int | None = 2  # e.g. 1

    def __post_init__(self):
        # Validate numeric ranges
        if not (0 < self.eff_charge <= 1) or not (0 < self.eff_discharge <= 1):
            raise ValueError("Efficiencies must be between 0 and 1")
        if self.min_soc_mwh < 0 or self.max_soc_mwh > self.capacity_mwh:
            raise ValueError("min_soc must be ≥0 and max_soc ≤ capacity")
        if self.max_charge_power_mw <= 0 or self.max_discharge_power_mw <= 0:
            raise ValueError("Power ratings must be positive")
        if self.degradation_cost_per_mwh is not None and self.degradation_cost_per_mwh < 0:
            raise ValueError("degradation_cost_per_mwh cannot be negative")
        if self.max_cycles_per_day is not None and self.max_cycles_per_day < 0:
            raise ValueError("max_cycles_per_day cannot be negative")
