"""Physical consistency of the dispatch optimizers.

Each case has a price series where the correct profit is known in closed form, so any
energy created by the formulation shows up as a non-zero PnL.
"""

import numpy as np
import pytest

from energy_trading.evaluation.pnl import greedy_pnl, mip_pnl
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.optimization.cvar_battery_optimizer import CVaRBatteryOptimizer
from energy_trading.optimization.nonanticipative_stochastic_optimizer import NonAnticipatativeStochasticOptimizer
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory

LEG_EFF = float(np.sqrt(0.9))


def _battery(initial_soc: float = 0.0) -> BatterySpec:
    return BatterySpec(
        name="test",
        capacity_mwh=2.0,
        initial_soc_mwh=initial_soc,
        max_charge_power_mw=1.0,
        max_discharge_power_mw=1.0,
        eff_charge=LEG_EFF,
        eff_discharge=LEG_EFF,
        min_soc_mwh=0.0,
        max_soc_mwh=2.0,
    )


def _solve_deterministic(prices: list[float], initial_soc: float = 0.0, **kwargs):
    ds = (np.datetime64("2025-01-01T00") + np.arange(len(prices)) * np.timedelta64(1, "h")).astype("datetime64[ns]")
    trajectory = PriceTrajectory(ds=ds, prices=np.asarray(prices, dtype=float), freq="1h")
    result = BatteryOptimizer([_battery(initial_soc)], OptimizationInput([trajectory]), **kwargs).solve()
    pnl = mip_pnl(np.asarray(prices, dtype=float), result.charge[0, 0], result.discharge[0, 0])
    return pnl, result


def test_flat_prices_earn_nothing_from_empty_battery():
    pnl, result = _solve_deterministic([50.0] * 6)
    assert pnl == pytest.approx(0.0, abs=1e-6)
    assert result.discharge[0, 0, -1] == pytest.approx(0.0, abs=1e-9)


def test_last_hour_discharge_draws_on_stored_energy():
    # Only the last hour is expensive. An empty battery can charge once and sell in the last hour.
    pnl, result = _solve_deterministic([10.0, 10.0, 10.0, 100.0])
    assert result.final_soc is not None
    assert result.final_soc[0, 0] >= -1e-9
    # The last hour delivers at most 1 MWh. That needs 1/eff MWh in storage, drawn from the
    # grid as 1/eff^2 = 1/0.9 MWh at price 10.
    assert pnl == pytest.approx(100.0 - 10.0 / 0.9, abs=1e-6)


def test_energy_neutral_blocks_selling_initial_energy():
    pnl, result = _solve_deterministic([50.0] * 6, initial_soc=1.0)
    assert pnl == pytest.approx(0.0, abs=1e-6)
    assert result.final_soc[0, 0] >= 1.0 - 1e-9


def test_energy_neutral_can_be_switched_off():
    pnl, result = _solve_deterministic([50.0] * 6, initial_soc=1.0, energy_neutral=False)
    # The stored 1 MWh is sold: 1 MW output in one hour uses 1/eff MWh, more than is stored,
    # so the whole 1 MWh goes out and delivers eff MWh at 50.
    assert pnl == pytest.approx(50.0 * LEG_EFF, abs=1e-6)
    assert result.final_soc[0, 0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("optimizer_cls", [NonAnticipatativeStochasticOptimizer, CVaRBatteryOptimizer])
def test_stochastic_optimizers_earn_nothing_on_flat_prices(optimizer_cls):
    scenarios = np.array([[50.0] * 6, [60.0] * 6])
    result = optimizer_cls(_battery()).optimize(scenarios)
    assert result.objective_value == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(result.scenario_pnl, 0.0, atol=1e-6)
    assert result.final_soc is not None and result.final_soc >= -1e-9


def _cvar(pnl: np.ndarray, alpha: float = 0.9) -> float:
    worst = np.sort(pnl)[: int(np.ceil((1 - alpha) * len(pnl)))]
    return float(worst.mean())


def test_cvar_trades_expected_pnl_for_tail_protection():
    rng = np.random.default_rng(0)
    base = 60 + 40 * np.sin(np.linspace(0, 4 * np.pi, 24))
    scenarios = base + rng.normal(0, 25, (20, 24))
    scenarios[:, 18] += rng.choice([0.0, -300.0], 20, p=[0.8, 0.2])

    risk_neutral = CVaRBatteryOptimizer(_battery(), lambda_cvar=0.0).optimize(scenarios)
    risk_averse = CVaRBatteryOptimizer(_battery(), lambda_cvar=2.0).optimize(scenarios)

    assert risk_averse.scenario_pnl.mean() <= risk_neutral.scenario_pnl.mean() + 1e-6
    assert _cvar(risk_averse.scenario_pnl) > _cvar(risk_neutral.scenario_pnl)
    # A risk-averse schedule still trades; it does not collapse to doing nothing.
    assert risk_averse.scenario_pnl.mean() > 0.5 * risk_neutral.scenario_pnl.mean()


def test_greedy_cannot_sell_before_buying():
    prices = np.array([200.0, 200.0, 200.0, 10.0, 10.0, 10.0])
    assert greedy_pnl(prices, prices, _battery()) == pytest.approx(0.0, abs=1e-9)


def test_greedy_never_beats_mip_with_perfect_forecast():
    rng = np.random.default_rng(1)
    for _ in range(20):
        prices = 60 + 40 * np.sin(np.linspace(0, 2 * np.pi, 24) + rng.uniform(0, 2 * np.pi)) + rng.normal(0, 15, 24)
        mip, _ = _solve_deterministic(prices.tolist())
        assert greedy_pnl(prices, prices, _battery()) <= mip + 1e-6
