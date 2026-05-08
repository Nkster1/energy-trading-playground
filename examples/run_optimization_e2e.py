"""End-to-end battery optimization pipeline."""

import time

import numpy as np

from energy_trading.data.load_data import load_price_data
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory
from energy_trading.optimization.battery_optimizer import BatteryOptimizer


def make_optimization_input(horizon_hours: int) -> OptimizationInput:
    prices_df = load_price_data().head(horizon_hours)
    ds = prices_df["ds"].values.astype("datetime64[ns]")
    prices = prices_df["price"].values.astype(np.float64)
    return OptimizationInput(
        trajectories=[PriceTrajectory(ds=ds, prices=prices, freq="1h")],
    )


BATTERY_CONFIGS = {
    "default": BatterySpec(
        name="Standard_Battery_4h",
        capacity_mwh=100.0,
        max_charge_power_mw=25.0,
        max_discharge_power_mw=25.0,
        min_soc_mwh=5.0,
        max_soc_mwh=95.0,
        initial_soc_mwh=50.0,
        degradation_cost_per_mwh=2.5,
        eff_charge=0.95,
        eff_discharge=0.95,
    ),
    "large": BatterySpec(
        name="Large_Battery_8h",
        capacity_mwh=200.0,
        max_charge_power_mw=25.0,
        max_discharge_power_mw=25.0,
        min_soc_mwh=10.0,
        max_soc_mwh=190.0,
        initial_soc_mwh=100.0,
        degradation_cost_per_mwh=3.0,
        eff_charge=0.93,
        eff_discharge=0.93,
    ),
    "fast": BatterySpec(
        name="Fast_Battery_2h",
        capacity_mwh=50.0,
        max_charge_power_mw=50.0,
        max_discharge_power_mw=50.0,
        min_soc_mwh=2.0,
        max_soc_mwh=48.0,
        initial_soc_mwh=25.0,
        degradation_cost_per_mwh=4.0,
        eff_charge=0.90,
        eff_discharge=0.90,
    ),
}


def main(horizon_days: int = 5, battery_config: str = "default"):
    print(f"Battery optimization: {horizon_days} days, config={battery_config}")

    opt_input = make_optimization_input(horizon_hours=horizon_days * 24)
    battery = BATTERY_CONFIGS[battery_config]

    t0 = time.time()
    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()
    elapsed = time.time() - t0

    prices = opt_input.trajectories[0].prices
    charge = result.charge[0, 0, :]
    discharge = result.discharge[0, 0, :]

    gross_revenue = (discharge * prices).sum() - (charge * prices).sum()
    total_cycled = charge.sum() + discharge.sum()
    degradation_cost = total_cycled * (battery.degradation_cost_per_mwh or 0.0)
    net_revenue = gross_revenue - degradation_cost

    print(f"Solved in {elapsed:.3f}s | Objective: EUR {result.objective_value:.2f}")
    print(f"Gross revenue: EUR {gross_revenue:.2f} | Degradation: EUR {degradation_cost:.2f} | Net: EUR {net_revenue:.2f}")
    print(f"Charged: {charge.sum():.1f} MWh | Discharged: {discharge.sum():.1f} MWh")

    return result, opt_input, battery


if __name__ == "__main__":
    main()
