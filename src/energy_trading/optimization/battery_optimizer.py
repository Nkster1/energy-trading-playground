"""Battery dispatch optimizer using HiGHS via PyOptInterface."""

import time
from dataclasses import dataclass

import numpy as np
import pyoptinterface as poi
from pyoptinterface import ObjectiveSense, VariableDomain, highs

from energy_trading.types import BatterySpec, OptimizationInput


@dataclass
class OptimizationResult:
    soc: np.ndarray       # (n_scenarios, n_batteries, n_hours)
    charge: np.ndarray    # (n_scenarios, n_batteries, n_hours)
    discharge: np.ndarray  # (n_scenarios, n_batteries, n_hours)
    objective_value: float
    solve_time: float
    final_soc: np.ndarray | None = None  # (n_scenarios, n_batteries): SOC after the last hour


class BatteryOptimizer:
    """MILP battery dispatch optimizer.

    Solves a single MILP over all scenarios simultaneously.
    Single trajectory = deterministic; multiple trajectories = stochastic
    (objective averaged across scenarios).

    When ``two_stage=True``, the optimizer enforces that the first hour's
    charge, discharge, and indicator decisions are identical across all
    scenarios (the "here-and-now" constraint in a two-stage stochastic
    program).  Only the recourse decisions for hours 1..H-1 are allowed
    to differ per scenario.

    When ``two_stage=False`` (default, backward-compatible), each scenario
    has fully independent decision variables — the objective is still
    averaged but there is no non-anticipativity constraint.

    The SOC balance covers every hour, including the last: ``soc`` holds the
    state at the start of each hour and ``final_soc`` the state after the
    last hour. With ``energy_neutral=True`` (default) the final SOC must be at
    least the initial SOC, so energy held at the start cannot be sold as profit.
    """

    def __init__(
        self,
        batteries: list[BatterySpec],
        optimization_input: OptimizationInput,
        *,
        two_stage: bool = False,
        energy_neutral: bool = True,
    ):
        self.batteries = batteries
        self.optimization_input = optimization_input
        self.two_stage = two_stage
        self.energy_neutral = energy_neutral

        self.n_scenarios = optimization_input.n_scenarios
        self.n_batteries = len(batteries)
        self.n_hours = optimization_input.n_hours

        self._setup_arrays()

    def _setup_arrays(self) -> None:
        self.max_charge_power = np.array([b.max_charge_power_mw for b in self.batteries])
        self.max_discharge_power = np.array([b.max_discharge_power_mw for b in self.batteries])
        self.eff_charge = np.array([b.eff_charge for b in self.batteries])
        self.eff_discharge = np.array([b.eff_discharge for b in self.batteries])
        self.min_soc = np.array([b.min_soc_mwh for b in self.batteries])
        self.max_soc = np.array([b.max_soc_mwh for b in self.batteries])
        self.initial_soc = np.array([getattr(b, "initial_soc_mwh", b.min_soc_mwh) for b in self.batteries])
        self.degradation_costs = np.array([
            b.degradation_cost_per_mwh if b.degradation_cost_per_mwh is not None else 0.0
            for b in self.batteries
        ])
        self.prices = np.array([t.prices for t in self.optimization_input.trajectories])  # (S, H)

    def _create_variables(self, model: highs.Model):
        self.soc_vars = []
        self.charge_vars = []
        self.discharge_vars = []
        self.indicator_vars = []
        self.soc_end_vars = []

        for s in range(self.n_scenarios):
            self.soc_end_vars.append([
                model.add_variable(lb=self.min_soc[b], ub=self.max_soc[b], domain=VariableDomain.Continuous, name=f"soc_end_{s}_{b}")
                for b in range(self.n_batteries)
            ])
            soc_s, charge_s, discharge_s, indicator_s = [], [], [], []
            for b in range(self.n_batteries):
                soc_b, charge_b, discharge_b, indicator_b = [], [], [], []
                for h in range(self.n_hours):
                    soc_b.append(model.add_variable(lb=self.min_soc[b], ub=self.max_soc[b], domain=VariableDomain.Continuous, name=f"soc_{s}_{b}_{h}"))
                    charge_b.append(model.add_variable(lb=0.0, ub=self.max_charge_power[b], domain=VariableDomain.Continuous, name=f"charge_{s}_{b}_{h}"))
                    discharge_b.append(model.add_variable(lb=0.0, ub=self.max_discharge_power[b], domain=VariableDomain.Continuous, name=f"discharge_{s}_{b}_{h}"))
                    indicator_b.append(model.add_variable(lb=0, ub=1, domain=VariableDomain.Binary, name=f"indicator_{s}_{b}_{h}"))
                soc_s.append(soc_b); charge_s.append(charge_b); discharge_s.append(discharge_b); indicator_s.append(indicator_b)
            self.soc_vars.append(soc_s); self.charge_vars.append(charge_s); self.discharge_vars.append(discharge_s); self.indicator_vars.append(indicator_s)

    def _build_constraints(self, model: highs.Model) -> None:
        M = float(np.max(np.maximum(self.max_charge_power, self.max_discharge_power)) * 2.0)

        for s in range(self.n_scenarios):
            for b in range(self.n_batteries):
                model.add_linear_constraint(self.soc_vars[s][b][0], poi.Eq, self.initial_soc[b], name=f"init_soc_{s}_{b}")
                for h in range(self.n_hours):
                    soc_next = self.soc_vars[s][b][h + 1] if h < self.n_hours - 1 else self.soc_end_vars[s][b]
                    expr = (soc_next - self.soc_vars[s][b][h]
                            - self.eff_charge[b] * self.charge_vars[s][b][h]
                            + (1.0 / self.eff_discharge[b]) * self.discharge_vars[s][b][h])
                    model.add_linear_constraint(expr, poi.Eq, 0.0, name=f"flow_{s}_{b}_{h}")
                if self.energy_neutral:
                    model.add_linear_constraint(
                        self.soc_end_vars[s][b], poi.Geq, self.initial_soc[b], name=f"terminal_soc_{s}_{b}"
                    )
                for h in range(self.n_hours):
                    c = self.charge_vars[s][b][h]
                    d = self.discharge_vars[s][b][h]
                    u = self.indicator_vars[s][b][h]
                    model.add_linear_constraint(c - M * u, poi.Leq, 0.0, name=f"cexcl_{s}_{b}_{h}")
                    model.add_linear_constraint(d + M * u - M, poi.Leq, 0.0, name=f"dexcl_{s}_{b}_{h}")

        # Two-stage non-anticipativity: first hour must be identical across all scenarios.
        # Only added when two_stage=True and there are multiple scenarios.
        if self.two_stage and self.n_scenarios > 1:
            for s in range(1, self.n_scenarios):
                for b in range(self.n_batteries):
                    # charge[s, b, 0] = charge[0, b, 0]
                    model.add_linear_constraint(
                        self.charge_vars[s][b][0] - self.charge_vars[0][b][0],
                        poi.Eq,
                        0.0,
                        name=f"nonanticip_charge_{s}_{b}",
                    )
                    # discharge[s, b, 0] = discharge[0, b, 0]
                    model.add_linear_constraint(
                        self.discharge_vars[s][b][0] - self.discharge_vars[0][b][0],
                        poi.Eq,
                        0.0,
                        name=f"nonanticip_discharge_{s}_{b}",
                    )
                    # indicator[s, b, 0] = indicator[0, b, 0]  (integer linking constraint)
                    model.add_linear_constraint(
                        self.indicator_vars[s][b][0] - self.indicator_vars[0][b][0],
                        poi.Eq,
                        0.0,
                        name=f"nonanticip_indicator_{s}_{b}",
                    )

    def _build_objective(self, model: highs.Model) -> None:
        total_expr = None
        for s in range(self.n_scenarios):
            for b in range(self.n_batteries):
                for h in range(self.n_hours):
                    price = self.prices[s, h]
                    c = self.charge_vars[s][b][h]
                    d = self.discharge_vars[s][b][h]
                    term = price * (d - c) - self.degradation_costs[b] * (c + d)
                    total_expr = term if total_expr is None else total_expr + term
        model.set_objective(total_expr * (1.0 / self.n_scenarios), ObjectiveSense.Maximize)

    def solve(self) -> OptimizationResult:
        t0 = time.time()
        model = highs.Model()
        model.set_raw_option_bool("output_flag", False)

        self._create_variables(model)
        self._build_constraints(model)
        self._build_objective(model)
        model.optimize()

        soc = np.zeros((self.n_scenarios, self.n_batteries, self.n_hours))
        charge = np.zeros((self.n_scenarios, self.n_batteries, self.n_hours))
        discharge = np.zeros((self.n_scenarios, self.n_batteries, self.n_hours))
        final_soc = np.zeros((self.n_scenarios, self.n_batteries))

        for s in range(self.n_scenarios):
            for b in range(self.n_batteries):
                final_soc[s, b] = model.get_value(self.soc_end_vars[s][b])
                for h in range(self.n_hours):
                    soc[s, b, h] = model.get_value(self.soc_vars[s][b][h])
                    charge[s, b, h] = model.get_value(self.charge_vars[s][b][h])
                    discharge[s, b, h] = model.get_value(self.discharge_vars[s][b][h])

        return OptimizationResult(
            soc=soc,
            charge=charge,
            discharge=discharge,
            objective_value=model.get_obj_value(),
            solve_time=time.time() - t0,
            final_soc=final_soc,
        )
