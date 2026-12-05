"""Tests for CVaRBatteryOptimizer.

Key correctness invariants:
1. lambda_cvar=0 must produce PnL within 0.01 EUR of base NonAnticipatativeStochasticOptimizer
2. Output shapes must be (n_hours,) for charge/discharge/soc
3. All outputs must be finite (no NaN/Inf)
4. Higher lambda_cvar -> lower or equal E[PnL] (conservatism increases with lambda)
"""

from __future__ import annotations

import numpy as np
import pytest

from energy_trading.optimization.cvar_battery_optimizer import CVaRBatteryOptimizer
from energy_trading.optimization.nonanticipative_stochastic_optimizer import NonAnticipatativeStochasticOptimizer
from energy_trading.types import BatterySpec


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_battery() -> BatterySpec:
    """Small 2 MWh / 1 MW battery for fast tests."""
    return BatterySpec(
        name="test_battery",
        capacity_mwh=2.0,
        initial_soc_mwh=0.5,
        max_charge_power_mw=1.0,
        max_discharge_power_mw=1.0,
        eff_charge=0.95,
        eff_discharge=0.95,
        min_soc_mwh=0.0,
        max_soc_mwh=2.0,
    )


@pytest.fixture
def simple_scenarios() -> np.ndarray:
    """10 scenarios × 12 hours with some variation."""
    rng = np.random.default_rng(42)
    base = np.array([50, 45, 40, 35, 30, 60, 80, 100, 90, 70, 55, 45], dtype=float)
    # Add noise + occasional spikes in some scenarios
    scenarios = np.tile(base, (10, 1)) + rng.normal(0, 5, (10, 12))
    # Add spike in scenario 0 and 1
    scenarios[0, 7] = 200.0
    scenarios[1, 6] = 180.0
    return scenarios


@pytest.fixture
def spike_scenarios() -> np.ndarray:
    """20 scenarios × 38 hours — representative of spike_iter03 folds."""
    rng = np.random.default_rng(123)
    n_scenarios, n_hours = 20, 38
    base = 60.0 + 20.0 * np.sin(np.linspace(0, 2 * np.pi, n_hours))
    scenarios = np.tile(base, (n_scenarios, 1)) + rng.normal(0, 10, (n_scenarios, n_hours))
    # Add spikes in 3 scenarios at evening peak
    for s in [0, 3, 7]:
        scenarios[s, 18:22] = rng.uniform(150, 250, 4)
    return scenarios


# ---------------------------------------------------------------------------
# Test 1: lambda_cvar=0 correctness — must match base optimizer within 0.01 EUR
# ---------------------------------------------------------------------------

def test_lambda_zero_matches_base_optimizer(small_battery, simple_scenarios):
    """CVaRBatteryOptimizer(lambda=0) PnL must equal base optimizer within 0.01 EUR."""
    base_opt = NonAnticipatativeStochasticOptimizer(battery_spec=small_battery)
    cvar_opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.0, alpha=0.9)

    base_result = base_opt.optimize(simple_scenarios)
    cvar_result = cvar_opt.optimize(simple_scenarios)

    # Compare mean scenario PnL (realized PnL, not objective value)
    base_epnl = float(np.mean(base_result.scenario_pnl))
    cvar_epnl = float(np.mean(cvar_result.scenario_pnl))

    assert abs(base_epnl - cvar_epnl) < 0.01, (
        f"lambda=0 CVaR PnL {cvar_epnl:.4f} deviates from base {base_epnl:.4f} "
        f"by {abs(base_epnl - cvar_epnl):.4f} EUR (tolerance: 0.01)"
    )


def test_lambda_zero_charge_discharge_match_base(small_battery, simple_scenarios):
    """CVaRBatteryOptimizer(lambda=0) charge/discharge schedule must match base."""
    base_opt = NonAnticipatativeStochasticOptimizer(battery_spec=small_battery)
    cvar_opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.0, alpha=0.9)

    base_result = base_opt.optimize(simple_scenarios)
    cvar_result = cvar_opt.optimize(simple_scenarios)

    # Schedule should be essentially identical (within 0.01 MW)
    np.testing.assert_allclose(base_result.charge, cvar_result.charge, atol=0.01,
                                err_msg="Charge schedule differs at lambda=0")
    np.testing.assert_allclose(base_result.discharge, cvar_result.discharge, atol=0.01,
                                err_msg="Discharge schedule differs at lambda=0")


# ---------------------------------------------------------------------------
# Test 2: Output shape
# ---------------------------------------------------------------------------

def test_output_shape(small_battery, simple_scenarios):
    """charge, discharge, soc must have shape (n_hours,)."""
    n_hours = simple_scenarios.shape[1]
    opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.1, alpha=0.9)
    result = opt.optimize(simple_scenarios)

    assert result.charge.shape == (n_hours,), f"charge shape {result.charge.shape} != ({n_hours},)"
    assert result.discharge.shape == (n_hours,), f"discharge shape {result.discharge.shape} != ({n_hours},)"
    assert result.soc.shape == (n_hours,), f"soc shape {result.soc.shape} != ({n_hours},)"
    assert result.scenario_pnl.shape == (simple_scenarios.shape[0],)


def test_output_shape_large(small_battery, spike_scenarios):
    """Shape test with 20 scenarios × 38 hours."""
    n_scenarios, n_hours = spike_scenarios.shape
    opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.1, alpha=0.9)
    result = opt.optimize(spike_scenarios)

    assert result.charge.shape == (n_hours,)
    assert result.discharge.shape == (n_hours,)
    assert result.soc.shape == (n_hours,)
    assert result.scenario_pnl.shape == (n_scenarios,)


# ---------------------------------------------------------------------------
# Test 3: All-finite (no NaN or Inf)
# ---------------------------------------------------------------------------

def test_outputs_all_finite(small_battery, spike_scenarios):
    """No NaN or Inf in any output field."""
    opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.1, alpha=0.9)
    result = opt.optimize(spike_scenarios)

    assert np.all(np.isfinite(result.charge)), "charge contains non-finite values"
    assert np.all(np.isfinite(result.discharge)), "discharge contains non-finite values"
    assert np.all(np.isfinite(result.soc)), "soc contains non-finite values"
    assert np.all(np.isfinite(result.scenario_pnl)), "scenario_pnl contains non-finite values"
    assert np.isfinite(result.objective_value), f"objective_value is not finite: {result.objective_value}"


# ---------------------------------------------------------------------------
# Test 4: Lambda sensitivity monotonicity
# Higher lambda → lower or equal E[PnL] (more conservative)
# ---------------------------------------------------------------------------

def test_lambda_monotonicity(small_battery, spike_scenarios):
    """Higher lambda_cvar must produce lower or equal mean E[PnL]."""
    lambdas = [0.0, 0.05, 0.1, 0.2]
    epnls = []

    for lam in lambdas:
        opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=lam, alpha=0.9)
        result = opt.optimize(spike_scenarios)
        epnls.append(float(np.mean(result.scenario_pnl)))

    # E[PnL] should be weakly decreasing with lambda
    for i in range(len(lambdas) - 1):
        assert epnls[i] >= epnls[i + 1] - 0.05, (
            f"Monotonicity violated: E[PnL] at lambda={lambdas[i]} ({epnls[i]:.4f}) "
            f"< E[PnL] at lambda={lambdas[i+1]} ({epnls[i+1]:.4f})"
        )


# ---------------------------------------------------------------------------
# Test 5: Physical feasibility
# ---------------------------------------------------------------------------

def test_physical_constraints(small_battery, spike_scenarios):
    """Charge, discharge, and SOC must respect battery physical limits."""
    opt = CVaRBatteryOptimizer(battery_spec=small_battery, lambda_cvar=0.1, alpha=0.9)
    result = opt.optimize(spike_scenarios)

    spec = small_battery
    tol = 1e-4  # numerical tolerance for MIP

    assert np.all(result.charge >= -tol), "Charge has negative values"
    assert np.all(result.charge <= spec.max_charge_power_mw + tol), "Charge exceeds max_charge_power_mw"
    assert np.all(result.discharge >= -tol), "Discharge has negative values"
    assert np.all(result.discharge <= spec.max_discharge_power_mw + tol), "Discharge exceeds max_discharge_power_mw"
    assert np.all(result.soc >= spec.min_soc_mwh - tol), "SOC below min_soc_mwh"
    assert np.all(result.soc <= spec.max_soc_mwh + tol), "SOC exceeds max_soc_mwh"


# ---------------------------------------------------------------------------
# Test 6: Construction validation
# ---------------------------------------------------------------------------

def test_invalid_lambda():
    """Negative lambda_cvar raises ValueError."""
    spec = BatterySpec()
    with pytest.raises(ValueError, match="lambda_cvar"):
        CVaRBatteryOptimizer(battery_spec=spec, lambda_cvar=-0.1)


def test_invalid_alpha():
    """alpha outside (0, 1) raises ValueError."""
    spec = BatterySpec()
    with pytest.raises(ValueError, match="alpha"):
        CVaRBatteryOptimizer(battery_spec=spec, alpha=1.0)
    with pytest.raises(ValueError, match="alpha"):
        CVaRBatteryOptimizer(battery_spec=spec, alpha=0.0)


def test_invalid_input_shape(small_battery):
    """1-D price_scenarios raises ValueError."""
    opt = CVaRBatteryOptimizer(battery_spec=small_battery)
    with pytest.raises(ValueError, match="2-D"):
        opt.optimize(np.array([1.0, 2.0, 3.0]))
