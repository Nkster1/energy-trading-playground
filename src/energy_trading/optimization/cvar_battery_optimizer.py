"""CVaR-augmented non-anticipative stochastic battery dispatch optimizer.

Extends NonAnticipatativeStochasticOptimizer with a CVaR term in the objective:

    max  (1/S) * sum_s PnL_s + lambda_cvar * CVaR_alpha(PnL)

    CVaR_alpha(PnL) = max over zeta of  zeta - 1/((1 - alpha) * S) * sum_s phi_s
    with  phi_s >= zeta - PnL_s  and  phi_s >= 0

zeta is the value-at-risk of PnL at level 1 - alpha, and phi_s is how far scenario s falls
below it. CVaR_alpha(PnL) is the mean PnL of the worst (1 - alpha) share of scenarios, so a
larger lambda_cvar rewards schedules whose bad scenarios are less bad.

The reformulation adds S + 1 continuous variables and S linear constraints to the base
problem. With lambda_cvar = 0 the objective equals the base optimizer's.

CVaR breaks the mean-price equivalence of the non-anticipative formulation: with
lambda_cvar > 0 the schedule gives up some expected PnL to raise PnL in the worst scenarios.
"""

import time

import numpy as np
import pyoptinterface as poi
from pyoptinterface import ObjectiveSense, VariableDomain, highs

from energy_trading.optimization.nonanticipative_stochastic_optimizer import (
    NonAnticipatativeStochasticOptimizer,
    StochasticOptimizationResult,
    add_shared_schedule_constraints,
)
from energy_trading.types import BatterySpec


class CVaRBatteryOptimizer(NonAnticipatativeStochasticOptimizer):
    """CVaR-augmented non-anticipative stochastic battery dispatch optimizer.

    Adds a CVaR risk penalty to the standard mean-price objective. The penalty
    forces the optimizer to hedge against the worst (1-alpha) fraction of scenarios,
    breaking the mean-price equivalence of the base formulation.

    Parameters
    ----------
    battery_spec:
        Battery physical parameters.
    lambda_cvar:
        Risk-aversion weight (default 0.1). Higher values → more conservative.
        At lambda_cvar=0, reduces to base NonAnticipatativeStochasticOptimizer.
    alpha:
        CVaR confidence level (default 0.9). CVaR_0.9 = expected loss in worst 10%
        of scenarios.
    """

    def __init__(
        self,
        battery_spec: BatterySpec,
        lambda_cvar: float = 0.1,
        alpha: float = 0.9,
        energy_neutral: bool = True,
    ) -> None:
        super().__init__(battery_spec=battery_spec, energy_neutral=energy_neutral)
        if lambda_cvar < 0:
            raise ValueError(f"lambda_cvar must be >= 0, got {lambda_cvar}")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.lambda_cvar = lambda_cvar
        self.alpha = alpha

    def optimize(
        self,
        price_scenarios: np.ndarray,
        initial_soc: float | None = None,
    ) -> StochasticOptimizationResult:
        """Solve the CVaR-augmented stochastic dispatch problem.

        Parameters
        ----------
        price_scenarios:
            Price trajectories, shape (n_scenarios, n_hours), EUR/MWh.
        initial_soc:
            Initial state of charge in MWh. Defaults to battery_spec.initial_soc_mwh.

        Returns
        -------
        StochasticOptimizationResult
            Shared charge/discharge schedule, per-scenario PnL, and CVaR-augmented
            objective value.
        """
        if price_scenarios.ndim != 2:
            raise ValueError(
                f"price_scenarios must be 2-D (n_scenarios, n_hours), got shape {price_scenarios.shape}"
            )

        n_scenarios, n_hours = price_scenarios.shape
        spec = self.battery_spec
        init_soc = initial_soc if initial_soc is not None else spec.initial_soc_mwh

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
                model.add_variable(
                    lb=0.0,
                    ub=spec.max_charge_power_mw,
                    domain=VariableDomain.Continuous,
                    name=f"c_{h}",
                )
            )
            discharge_vars.append(
                model.add_variable(
                    lb=0.0,
                    ub=spec.max_discharge_power_mw,
                    domain=VariableDomain.Continuous,
                    name=f"d_{h}",
                )
            )
            indicator_vars.append(
                model.add_variable(lb=0, ub=1, domain=VariableDomain.Binary, name=f"u_{h}")
            )
            soc_vars.append(
                model.add_variable(
                    lb=spec.min_soc_mwh,
                    ub=spec.max_soc_mwh,
                    domain=VariableDomain.Continuous,
                    name=f"soc_{h}",
                )
            )

        # --- CVaR auxiliary variables ---
        # ζ: unconstrained scalar (VaR estimate) — use wide finite bounds
        zeta = model.add_variable(lb=-1e9, ub=1e9, domain=VariableDomain.Continuous, name="zeta")

        # φ_s: CVaR slack per scenario, φ_s >= 0
        phi_vars = [
            model.add_variable(lb=0.0, ub=1e9, domain=VariableDomain.Continuous, name=f"phi_{s}")
            for s in range(n_scenarios)
        ]

        # --- Battery constraints ---
        soc_end = add_shared_schedule_constraints(
            model, spec, charge_vars, discharge_vars, indicator_vars, soc_vars, init_soc, self.energy_neutral
        )

        # --- CVaR constraints ---
        # For each scenario s:
        #   phi_s >= zeta - sum_h price[s,h] * (discharge[h] - charge[h])
        #   phi_s >= 0   (already enforced by lb=0 on phi_vars)
        degradation_cost = spec.degradation_cost_per_mwh if spec.degradation_cost_per_mwh is not None else 0.0

        for s in range(n_scenarios):
            # phi_s >= zeta - scenario_pnl_s
            # Rearranged: phi_s - zeta + sum_h price[s,h]*(d[h]-c[h]) >= 0
            cvar_expr = phi_vars[s] - zeta
            for h in range(n_hours):
                p = float(price_scenarios[s, h])
                cvar_expr = cvar_expr + p * (discharge_vars[h] - charge_vars[h])
                # subtract degradation from PnL side
                if degradation_cost > 0:
                    cvar_expr = cvar_expr - degradation_cost * (charge_vars[h] + discharge_vars[h])
            model.add_linear_constraint(cvar_expr, poi.Geq, 0.0, name=f"cvar_{s}")

        # --- Objective ---
        # max  (1/S) * sum_s sum_h p[s,h] * (d[h]-c[h])
        #      + lambda_cvar * (zeta - (1/((1-alpha)*S)) * sum_s phi_s)
        mean_prices = price_scenarios.mean(axis=0)  # (n_hours,)

        # Mean PnL term (equivalent to scenario-averaged sum for linear objectives)
        obj_expr = None
        for h in range(n_hours):
            p = float(mean_prices[h])
            c = charge_vars[h]
            d = discharge_vars[h]
            term = p * (d - c) - degradation_cost * (c + d)
            obj_expr = term if obj_expr is None else obj_expr + term

        # CVaR reward term
        if self.lambda_cvar > 0:
            cvar_scale = 1.0 / ((1.0 - self.alpha) * n_scenarios)
            # Add lambda * zeta
            obj_expr = obj_expr + self.lambda_cvar * zeta
            # Subtract lambda / ((1-alpha)*S) * sum_s phi_s
            for s in range(n_scenarios):
                obj_expr = obj_expr - self.lambda_cvar * cvar_scale * phi_vars[s]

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
