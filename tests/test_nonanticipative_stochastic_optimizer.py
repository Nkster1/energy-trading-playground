"""Tests for NonAnticipatativeStochasticOptimizer."""

import numpy as np
import pytest

from energy_trading.types import BatterySpec
from energy_trading.optimization.nonanticipative_stochastic_optimizer import (
    NonAnticipatativeStochasticOptimizer,
    StochasticOptimizationResult,
)


def _make_battery(
    capacity=100.0,
    power=25.0,
    initial_soc=50.0,
    min_soc=10.0,
    max_soc=90.0,
    eff=0.95,
) -> BatterySpec:
    return BatterySpec(
        name="test",
        capacity_mwh=capacity,
        initial_soc_mwh=initial_soc,
        max_charge_power_mw=power,
        max_discharge_power_mw=power,
        eff_charge=eff,
        eff_discharge=eff,
        min_soc_mwh=min_soc,
        max_soc_mwh=max_soc,
    )


def _make_scenarios(n_scenarios: int = 5, n_hours: int = 24, seed: int = 42) -> np.ndarray:
    """Generate synthetic price scenarios with base trajectory + random shocks."""
    rng = np.random.default_rng(seed)
    base = np.array([20.0 if h % 2 == 0 else 80.0 for h in range(n_hours)])
    shocks = rng.normal(0, 15.0, size=(n_scenarios, n_hours))
    return np.clip(base[None, :] + shocks, 0, 200).astype(np.float64)


def _solve(price_scenarios: np.ndarray, battery: BatterySpec | None = None) -> StochasticOptimizationResult:
    b = battery or _make_battery()
    opt = NonAnticipatativeStochasticOptimizer(battery_spec=b)
    return opt.optimize(price_scenarios)


# ---------------------------------------------------------------------------
# Shape and type tests
# ---------------------------------------------------------------------------

def test_result_shapes():
    """Output arrays must have correct shapes for a single-battery solve."""
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios)
    assert result.charge.shape == (24,)
    assert result.discharge.shape == (24,)
    assert result.soc.shape == (24,)
    assert result.scenario_pnl.shape == (5,)


def test_single_scenario():
    """Optimizer handles a single scenario (degenerate case)."""
    scenarios = _make_scenarios(n_scenarios=1, n_hours=12)
    result = _solve(scenarios)
    assert result.charge.shape == (12,)
    assert result.scenario_pnl.shape == (1,)


# ---------------------------------------------------------------------------
# Physical constraint tests
# ---------------------------------------------------------------------------

def test_charge_non_negative():
    """Charge must be non-negative at all hours."""
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios)
    assert np.all(result.charge >= -1e-8), f"Negative charge found: {result.charge.min():.6f}"


def test_discharge_non_negative():
    """Discharge must be non-negative at all hours."""
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios)
    assert np.all(result.discharge >= -1e-8), f"Negative discharge found: {result.discharge.min():.6f}"


def test_charge_within_power_limit():
    """Charge must not exceed max_charge_power_mw."""
    battery = _make_battery(power=20.0)
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios, battery)
    assert np.all(result.charge <= battery.max_charge_power_mw + 1e-6), (
        f"Charge exceeds power limit: max={result.charge.max():.4f}, limit={battery.max_charge_power_mw}"
    )


def test_discharge_within_power_limit():
    """Discharge must not exceed max_discharge_power_mw."""
    battery = _make_battery(power=20.0)
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios, battery)
    assert np.all(result.discharge <= battery.max_discharge_power_mw + 1e-6), (
        f"Discharge exceeds power limit: max={result.discharge.max():.4f}, limit={battery.max_discharge_power_mw}"
    )


def test_soc_within_bounds():
    """SOC must stay within [min_soc, max_soc] at all hours."""
    battery = _make_battery(min_soc=10.0, max_soc=90.0)
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios, battery)
    assert np.all(result.soc >= battery.min_soc_mwh - 1e-6), (
        f"SOC below min: {result.soc.min():.4f} < {battery.min_soc_mwh}"
    )
    assert np.all(result.soc <= battery.max_soc_mwh + 1e-6), (
        f"SOC above max: {result.soc.max():.4f} > {battery.max_soc_mwh}"
    )


def test_mutual_exclusion():
    """Charge and discharge must not both be non-zero in the same hour."""
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios)
    tol = 1e-6
    for h in range(24):
        c = result.charge[h]
        d = result.discharge[h]
        assert c < tol or d < tol, f"Mutual exclusion violated at h={h}: charge={c:.6f} discharge={d:.6f}"


def test_flow_balance():
    """SOC evolution must satisfy the flow balance equation at every hour."""
    battery = _make_battery()
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios, battery)
    for h in range(23):
        expected = (
            result.soc[h]
            + battery.eff_charge * result.charge[h]
            - result.discharge[h] / battery.eff_discharge
        )
        assert abs(result.soc[h + 1] - expected) < 1e-6, f"Flow balance violated at h={h}"


@pytest.mark.parametrize("initial_soc", [10.0, 25.0, 50.0, 75.0, 90.0])
def test_initial_soc_respected(initial_soc):
    """Initial SOC must equal the spec value at h=0."""
    battery = _make_battery(initial_soc=initial_soc)
    scenarios = _make_scenarios(n_scenarios=3, n_hours=12)
    opt = NonAnticipatativeStochasticOptimizer(battery_spec=battery)
    result = opt.optimize(scenarios)
    assert abs(result.soc[0] - initial_soc) < 1e-6, (
        f"Initial SOC mismatch: expected {initial_soc}, got {result.soc[0]:.6f}"
    )


# ---------------------------------------------------------------------------
# Non-anticipativity verification
# ---------------------------------------------------------------------------

def test_schedule_is_single_shared_schedule():
    """The optimizer returns a single schedule (not per-scenario arrays).

    With full non-anticipativity, charge[h] and discharge[h] are the same
    for all scenarios — the optimizer has exactly one set of decision variables.
    This is verified by checking the output shapes are (n_hours,) not (S, n_hours).
    """
    scenarios = _make_scenarios(n_scenarios=10, n_hours=38)
    result = _solve(scenarios)
    # Single schedule — not scenario-indexed
    assert result.charge.ndim == 1
    assert result.discharge.ndim == 1
    assert result.soc.ndim == 1
    assert result.charge.shape == (38,)


def test_scenario_pnl_computed_correctly():
    """Per-scenario PnL = sum_h price[s,h] * (discharge[h] - charge[h])."""
    battery = _make_battery()
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    result = _solve(scenarios, battery)
    for s in range(5):
        expected_pnl = float(np.sum(scenarios[s] * (result.discharge - result.charge)))
        assert abs(result.scenario_pnl[s] - expected_pnl) < 1e-4, (
            f"Scenario {s} PnL mismatch: expected {expected_pnl:.4f}, got {result.scenario_pnl[s]:.4f}"
        )


# ---------------------------------------------------------------------------
# Economic tests
# ---------------------------------------------------------------------------

def test_positive_pnl_with_clear_arbitrage():
    """Optimizer should generate positive PnL when there is a clear arbitrage opportunity."""
    # All scenarios agree: cheap at even hours, expensive at odd hours
    base = np.array([5.0 if h % 2 == 0 else 100.0 for h in range(24)])
    rng = np.random.default_rng(99)
    shocks = rng.normal(0, 5.0, size=(5, 24))
    scenarios = np.clip(base[None, :] + shocks, 0, 200)
    battery = _make_battery(initial_soc=10.0, min_soc=10.0, max_soc=90.0, power=10.0)
    result = _solve(scenarios, battery)
    mean_pnl = result.scenario_pnl.mean()
    assert mean_pnl > 0, f"Expected positive mean PnL but got {mean_pnl:.2f}"


def test_mean_price_equivalence():
    """Full non-anticipativity objective must equal mean-price deterministic result.

    For linear battery PnL: (1/S)*sum_s sum_h p[s,h]*(d[h]-c[h]) = sum_h mean_p[h]*(d[h]-c[h]).
    Both formulations should produce the same dispatch schedule and objective value.
    """
    import pandas as pd
    from energy_trading.types import OptimizationInput, PriceTrajectory
    from energy_trading.optimization.battery_optimizer import BatteryOptimizer

    battery = _make_battery()
    scenarios = _make_scenarios(n_scenarios=5, n_hours=24)
    mean_prices = scenarios.mean(axis=0)

    # Stochastic result
    stoch_opt = NonAnticipatativeStochasticOptimizer(battery_spec=battery)
    stoch_result = stoch_opt.optimize(scenarios)

    # Deterministic result on mean prices
    ds = np.arange(24).astype("datetime64[h]").astype("datetime64[ns]")
    traj = PriceTrajectory(ds=ds, prices=mean_prices, freq="1h")
    opt_input = OptimizationInput(trajectories=[traj])
    det_result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()

    # Objective values should be very close (within numerical tolerance)
    assert abs(stoch_result.objective_value - det_result.objective_value) < 1e-3, (
        f"Stochastic objective {stoch_result.objective_value:.4f} != "
        f"deterministic mean-price objective {det_result.objective_value:.4f}"
    )

    # Dispatch schedules should match (up to solver tolerance)
    np.testing.assert_allclose(stoch_result.charge, det_result.charge[0, 0, :], atol=1e-4)
    np.testing.assert_allclose(stoch_result.discharge, det_result.discharge[0, 0, :], atol=1e-4)


def test_invalid_input_shape():
    """Passing 1-D price array should raise ValueError."""
    battery = _make_battery()
    opt = NonAnticipatativeStochasticOptimizer(battery_spec=battery)
    with pytest.raises(ValueError, match="2-D"):
        opt.optimize(np.array([10.0, 20.0, 30.0]))
