"""BatteryOptimizer constraint correctness tests."""

import numpy as np
import pytest

from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory
from energy_trading.optimization.battery_optimizer import BatteryOptimizer


def _make_trajectory(prices: list[float], freq: str = "1h") -> PriceTrajectory:
    import pandas as pd
    ds = pd.date_range("2025-01-01", periods=len(prices), freq="h").values.astype("datetime64[ns]")
    return PriceTrajectory(ds=ds, prices=np.array(prices, dtype=np.float64), freq=freq)


def _make_battery(capacity=100.0, power=25.0, initial_soc=50.0, min_soc=10.0, max_soc=90.0) -> BatterySpec:
    return BatterySpec(
        name="test",
        capacity_mwh=capacity,
        initial_soc_mwh=initial_soc,
        max_charge_power_mw=power,
        max_discharge_power_mw=power,
        eff_charge=0.95,
        eff_discharge=0.95,
        min_soc_mwh=min_soc,
        max_soc_mwh=max_soc,
    )


def _solve(prices: list[float], battery: BatterySpec | None = None):
    b = battery or _make_battery()
    traj = _make_trajectory(prices)
    opt_input = OptimizationInput(trajectories=[traj])
    return BatteryOptimizer(batteries=[b], optimization_input=opt_input).solve()


def test_flow_balance():
    """SOC evolution must satisfy the flow balance equation at every hour."""
    prices = [10, 90, 10, 90, 10, 90, 10, 90, 10, 90, 10, 90, 10, 90, 10, 90,
              10, 90, 10, 90, 10, 90, 10, 90]
    battery = _make_battery()
    result = _solve(prices, battery)

    for h in range(len(prices) - 1):
        soc_curr = result.soc[0, 0, h]
        soc_next = result.soc[0, 0, h + 1]
        charge = result.charge[0, 0, h]
        discharge = result.discharge[0, 0, h]
        expected = soc_curr + battery.eff_charge * charge - discharge / battery.eff_discharge
        assert abs(soc_next - expected) < 1e-6, f"Flow balance violated at h={h}"


def test_mutual_exclusion():
    """Charge and discharge must not both be non-zero in the same hour."""
    prices = [10, 90] * 12
    result = _solve(prices)
    tol = 1e-6
    for h in range(24):
        c = result.charge[0, 0, h]
        d = result.discharge[0, 0, h]
        assert c < tol or d < tol, f"Mutual exclusion violated at h={h}: charge={c:.6f} discharge={d:.6f}"


def test_soc_bounds():
    """SOC must stay within [min_soc, max_soc] at all times."""
    battery = _make_battery(min_soc=10.0, max_soc=90.0)
    prices = [5, 95] * 12
    result = _solve(prices, battery)
    soc = result.soc[0, 0, :]
    assert np.all(soc >= battery.min_soc_mwh - 1e-6), f"SOC fell below min: {soc.min():.4f}"
    assert np.all(soc <= battery.max_soc_mwh + 1e-6), f"SOC exceeded max: {soc.max():.4f}"


@pytest.mark.parametrize("initial_soc", [10, 25, 50, 75, 90])
def test_initial_soc_respected(initial_soc):
    """Initial SOC must equal the spec value at h=0."""
    battery = _make_battery(initial_soc=float(initial_soc))
    prices = [30.0] * 24
    result = _solve(prices, battery)
    assert abs(result.soc[0, 0, 0] - initial_soc) < 1e-6, (
        f"Initial SOC mismatch: expected {initial_soc}, got {result.soc[0, 0, 0]:.6f}"
    )


def test_arbitrage_profitable():
    """Optimizer should generate positive PnL when there is a clear arbitrage opportunity."""
    prices = [5.0] * 8 + [100.0] * 8 + [5.0] * 8
    battery = _make_battery(initial_soc=10.0, min_soc=10.0, max_soc=90.0, power=10.0)
    result = _solve(prices, battery)
    prices_arr = np.array(prices)
    pnl = float(np.sum((result.discharge[0, 0, :] - result.charge[0, 0, :]) * prices_arr))
    assert pnl > 0, f"Expected positive PnL but got {pnl:.2f}"


def test_multiscenario_shape():
    """Multiple scenarios produce result arrays with correct shape (S, B, H)."""
    prices_a = [10.0, 90.0] * 12
    prices_b = [20.0, 80.0] * 12
    traj_a = _make_trajectory(prices_a)
    traj_b = _make_trajectory(prices_b)
    opt_input = OptimizationInput(trajectories=[traj_a, traj_b])
    battery = _make_battery()
    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()
    assert result.soc.shape == (2, 1, 24)
    assert result.charge.shape == (2, 1, 24)
    assert result.discharge.shape == (2, 1, 24)


def test_two_stage_nonanticipatory_first_hour():
    """two_stage=True: all scenarios must have the same charge/discharge in hour 0."""
    # Use two scenarios with very different price profiles so that without the constraint
    # they would make different decisions at h=0.
    # Scenario 0: cheap at h=0 (should charge), scenario 1: expensive at h=0 (should discharge).
    prices_a = [5.0, 95.0] * 12   # cheap first → wants to charge at h=0
    prices_b = [95.0, 5.0] * 12   # expensive first → wants to discharge at h=0
    traj_a = _make_trajectory(prices_a)
    traj_b = _make_trajectory(prices_b)
    opt_input = OptimizationInput(trajectories=[traj_a, traj_b])
    battery = _make_battery()

    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input, two_stage=True).solve()

    # Both scenarios must have the same first-hour charge and discharge
    assert abs(result.charge[0, 0, 0] - result.charge[1, 0, 0]) < 1e-6, (
        f"Non-anticipativity violated for charge at h=0: "
        f"s0={result.charge[0, 0, 0]:.6f}, s1={result.charge[1, 0, 0]:.6f}"
    )
    assert abs(result.discharge[0, 0, 0] - result.discharge[1, 0, 0]) < 1e-6, (
        f"Non-anticipativity violated for discharge at h=0: "
        f"s0={result.discharge[0, 0, 0]:.6f}, s1={result.discharge[1, 0, 0]:.6f}"
    )


def test_two_stage_recourse_can_differ():
    """two_stage=True: scenarios may differ for hours > 0 (recourse freedom)."""
    prices_a = [5.0, 95.0] * 12
    prices_b = [95.0, 5.0] * 12
    traj_a = _make_trajectory(prices_a)
    traj_b = _make_trajectory(prices_b)
    opt_input = OptimizationInput(trajectories=[traj_a, traj_b])
    battery = _make_battery()

    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input, two_stage=True).solve()

    # Scenarios should diverge after hour 0 — check at least one later hour differs
    later_hours = range(1, len(prices_a))
    any_differ = any(
        abs(result.charge[0, 0, h] - result.charge[1, 0, h]) > 1e-4
        or abs(result.discharge[0, 0, h] - result.discharge[1, 0, h]) > 1e-4
        for h in later_hours
    )
    assert any_differ, "Expected scenarios to diverge after h=0 but all recourse decisions matched"


def test_two_stage_default_false_is_backward_compatible():
    """Default two_stage=False behaves identically to the original optimizer."""
    prices = [10.0, 90.0] * 12
    traj = _make_trajectory(prices)
    opt_input = OptimizationInput(trajectories=[traj])
    battery = _make_battery()

    result_default = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()
    result_explicit = BatteryOptimizer(batteries=[battery], optimization_input=opt_input, two_stage=False).solve()

    np.testing.assert_allclose(result_default.charge, result_explicit.charge, atol=1e-8)
    np.testing.assert_allclose(result_default.discharge, result_explicit.discharge, atol=1e-8)
