"""Performance and correctness tests for BatteryOptimizer."""

import time
import numpy as np
import pytest

from energy_trading.data.load_data import load_price_data
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory
from energy_trading.optimization.battery_optimizer import BatteryOptimizer


def _make_input(n_hours: int = 72) -> OptimizationInput:
    prices_df = load_price_data().head(n_hours)
    ds = prices_df["ds"].values.astype("datetime64[ns]")
    prices = prices_df["price"].values.astype(np.float64)
    return OptimizationInput(
        trajectories=[PriceTrajectory(ds=ds, prices=prices, freq="1h")],
    )


def _make_battery(**kwargs) -> BatterySpec:
    defaults = dict(
        capacity_mwh=100.0,
        max_charge_power_mw=25.0,
        max_discharge_power_mw=25.0,
        min_soc_mwh=10.0,
        max_soc_mwh=90.0,
        initial_soc_mwh=50.0,
        degradation_cost_per_mwh=2.5,
    )
    defaults.update(kwargs)
    return BatterySpec(**defaults)


@pytest.fixture
def test_input():
    return _make_input(n_hours=72)


@pytest.fixture
def test_battery():
    return _make_battery()


def test_optimizer_solves(test_input, test_battery):
    start = time.time()
    result = BatteryOptimizer(batteries=[test_battery], optimization_input=test_input).solve()
    elapsed = time.time() - start

    assert result is not None
    assert result.soc.shape == (1, 1, 72)
    assert result.charge.shape == (1, 1, 72)
    assert result.discharge.shape == (1, 1, 72)
    assert result.objective_value > 0
    assert elapsed < 5.0


def test_soc_bounds_respected(test_input, test_battery):
    result = BatteryOptimizer(batteries=[test_battery], optimization_input=test_input).solve()
    assert np.all(result.soc >= test_battery.min_soc_mwh - 1e-6)
    assert np.all(result.soc <= test_battery.max_soc_mwh + 1e-6)


def test_power_bounds_respected(test_input, test_battery):
    result = BatteryOptimizer(batteries=[test_battery], optimization_input=test_input).solve()
    assert np.all(result.charge >= -1e-6)
    assert np.all(result.charge <= test_battery.max_charge_power_mw + 1e-6)
    assert np.all(result.discharge >= -1e-6)
    assert np.all(result.discharge <= test_battery.max_discharge_power_mw + 1e-6)


def test_initial_soc_respected(test_input, test_battery):
    result = BatteryOptimizer(batteries=[test_battery], optimization_input=test_input).solve()
    assert abs(result.soc[0, 0, 0] - test_battery.initial_soc_mwh) < 1e-6


def test_degradation_reduces_objective(test_input):
    battery_no_deg = _make_battery(degradation_cost_per_mwh=None)
    battery_with_deg = _make_battery(degradation_cost_per_mwh=5.0)

    result_no = BatteryOptimizer(batteries=[battery_no_deg], optimization_input=test_input).solve()
    result_with = BatteryOptimizer(batteries=[battery_with_deg], optimization_input=test_input).solve()

    assert result_with.objective_value < result_no.objective_value
