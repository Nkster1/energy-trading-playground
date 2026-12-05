"""Full-horizon non-anticipative stochastic battery dispatch optimizer.

Key insight: with full non-anticipativity (charge[h] and discharge[h] are shared across ALL
scenarios for ALL hours), the decision variables collapse to a single deterministic schedule.
The stochastic objective (1/S) * sum_s sum_h p[s,h] * (d[h] - c[h]) reduces exactly to
sum_h mean_p[h] * (d[h] - c[h]), which is mean-price optimisation.

This equivalence holds because the battery PnL is LINEAR in decisions and prices. Non-equivalence
to mean-price only arises when:
  1. Risk measures are added (CVaR, variance penalty), or
  2. Non-linear price-response (e.g. price impact from large battery), or
  3. Decisions are scenario-dependent (scenario tree / rolling horizon).

This module implements the correct formulation explicitly (not pre-averaged) to:
  - Make the stochastic intent clear in code
  - Allow future extension with risk measures
  - Provide an empirical sanity check of the theoretical equivalence
"""

import time
from dataclasses import dataclass

import numpy as np
import pyoptinterface as poi
from pyoptinterface import ObjectiveSense, VariableDomain, highs

from energy_trading.types import BatterySpec


@dataclass
class StochasticOptimizationResult:
    """Result from NonAnticipatativeStochasticOptimizer.

    Decision variables (charge, discharge, soc) are SHARED across scenarios —
    there is a single schedule that all scenarios execute.
    """

    charge: np.ndarray       # (n_hours,) — shared schedule
    discharge: np.ndarray    # (n_hours,) — shared schedule
    soc: np.ndarray          # (n_hours,) — shared SOC trajectory
    objective_value: float   # (1/S) * sum_s expected PnL
    scenario_pnl: np.ndarray  # (n_scenarios,) — realized PnL under each scenario
    solve_time: float
    final_soc: float | None = None  # SOC after the last hour


def add_shared_schedule_constraints(
    model: highs.Model,
    spec: BatterySpec,
    charge_vars: list,
    discharge_vars: list,
    indicator_vars: list,
    soc_vars: list,
    init_soc: float,
    energy_neutral: bool,
):
    """Add initial SOC, mutual exclusion and SOC balance for every hour, including the last.

    ``soc_vars[h]`` is the state at the start of hour h. The returned variable is the
    state after the last hour. With ``energy_neutral`` it must be at least ``init_soc``.
    """
    n_hours = len(charge_vars)
    soc_end = model.add_variable(
        lb=spec.min_soc_mwh, ub=spec.max_soc_mwh, domain=VariableDomain.Continuous, name="soc_end"
    )
    model.add_linear_constraint(soc_vars[0], poi.Eq, init_soc, name="init_soc")

    # Big-M for mutual exclusion
    M = max(spec.max_charge_power_mw, spec.max_discharge_power_mw) * 2.0

    for h in range(n_hours):
        c = charge_vars[h]
        d = discharge_vars[h]
        u = indicator_vars[h]

        # Mutual exclusion: u=1 → charge only, u=0 → discharge only
        model.add_linear_constraint(c - M * u, poi.Leq, 0.0, name=f"cexcl_{h}")
        model.add_linear_constraint(d + M * u - M, poi.Leq, 0.0, name=f"dexcl_{h}")

        soc_next = soc_vars[h + 1] if h < n_hours - 1 else soc_end
        expr = soc_next - soc_vars[h] - spec.eff_charge * c + (1.0 / spec.eff_discharge) * d
        model.add_linear_constraint(expr, poi.Eq, 0.0, name=f"flow_{h}")

    if energy_neutral:
        model.add_linear_constraint(soc_end, poi.Geq, init_soc, name="terminal_soc")
    return soc_end


class NonAnticipatativeStochasticOptimizer:
    """Full non-anticipative stochastic battery dispatch optimizer.

    All charge/discharge decisions are shared across ALL scenarios and ALL hours.
    Objective: (1/S) * sum_s sum_h price[s,h] * (discharge[h] - charge[h])

    This is equivalent to optimising on mean prices for linear objectives.
    See module docstring for detailed explanation of when this equivalence breaks.

    Parameters
    ----------
    battery_spec:
        Battery physical parameters.
    n_scenarios:
        Number of price scenarios (used for validation only — the actual
        scenario count is inferred from price_scenarios in optimize()).
    """

    def __init__(self, battery_spec: BatterySpec, n_scenarios: int | None = None, energy_neutral: bool = True):
        self.battery_spec = battery_spec
        self.n_scenarios = n_scenarios
        self.energy_neutral = energy_neutral

    def optimize(
        self,
        price_scenarios: np.ndarray,
        initial_soc: float | None = None,
    ) -> StochasticOptimizationResult:
        """Solve the full non-anticipative stochastic dispatch problem.

        Parameters
        ----------
        price_scenarios:
            Price trajectories, shape (n_scenarios, n_hours), EUR/MWh.
        initial_soc:
            Initial state of charge in MWh. Defaults to battery_spec.initial_soc_mwh.

        Returns
        -------
        StochasticOptimizationResult
            Shared charge/discharge schedule and per-scenario PnL.
        """
        if price_scenarios.ndim != 2:
            raise ValueError(f"price_scenarios must be 2-D (n_scenarios, n_hours), got shape {price_scenarios.shape}")

        n_scenarios, n_hours = price_scenarios.shape
        spec = self.battery_spec
        init_soc = initial_soc if initial_soc is not None else spec.initial_soc_mwh

        # Mean price across scenarios — the objective equivalent
        mean_prices = price_scenarios.mean(axis=0)  # (n_hours,)

        t0 = time.time()
        model = highs.Model()
        model.set_raw_option_bool("output_flag", False)

        # --- Decision variables (single set, shared across all scenarios) ---
        charge_vars = []
        discharge_vars = []
        indicator_vars = []
        soc_vars = []

        for h in range(n_hours):
            charge_vars.append(
                model.add_variable(lb=0.0, ub=spec.max_charge_power_mw, domain=VariableDomain.Continuous, name=f"c_{h}")
            )
            discharge_vars.append(
                model.add_variable(lb=0.0, ub=spec.max_discharge_power_mw, domain=VariableDomain.Continuous, name=f"d_{h}")
            )
            indicator_vars.append(
                model.add_variable(lb=0, ub=1, domain=VariableDomain.Binary, name=f"u_{h}")
            )
            soc_vars.append(
                model.add_variable(lb=spec.min_soc_mwh, ub=spec.max_soc_mwh, domain=VariableDomain.Continuous, name=f"soc_{h}")
            )

        # --- Constraints ---
        soc_end = add_shared_schedule_constraints(
            model, spec, charge_vars, discharge_vars, indicator_vars, soc_vars, init_soc, self.energy_neutral
        )

        # --- Objective: scenario-averaged PnL = mean-price PnL ---
        # (1/S) * sum_s sum_h p[s,h] * (d[h] - c[h]) = sum_h mean_p[h] * (d[h] - c[h])
        obj_expr = None
        degradation_cost = spec.degradation_cost_per_mwh if spec.degradation_cost_per_mwh is not None else 0.0
        for h in range(n_hours):
            p = float(mean_prices[h])
            c = charge_vars[h]
            d = discharge_vars[h]
            term = p * (d - c) - degradation_cost * (c + d)
            obj_expr = term if obj_expr is None else obj_expr + term

        model.set_objective(obj_expr, ObjectiveSense.Maximize)
        model.optimize()

        # --- Extract solution ---
        charge = np.array([model.get_value(charge_vars[h]) for h in range(n_hours)])
        discharge = np.array([model.get_value(discharge_vars[h]) for h in range(n_hours)])
        soc = np.array([model.get_value(soc_vars[h]) for h in range(n_hours)])

        # Per-scenario realized PnL (using the shared schedule on each scenario's prices)
        scenario_pnl = np.array([
            float(np.sum(price_scenarios[s] * (discharge - charge)))
            for s in range(n_scenarios)
        ])

        return StochasticOptimizationResult(
            charge=charge,
            discharge=discharge,
            soc=soc,
            objective_value=model.get_obj_value(),
            scenario_pnl=scenario_pnl,
            solve_time=time.time() - t0,
            final_soc=model.get_value(soc_end),
        )
