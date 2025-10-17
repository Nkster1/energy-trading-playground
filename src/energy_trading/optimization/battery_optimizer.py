"""
optimization_interface.py

Modular, HiGHS-based battery dispatch optimizer using PyOptInterface and SOLID principles.
"""

from abc import abstractmethod
from dataclasses import dataclass

import pandas as pd
import pyoptinterface as poi
from pyoptinterface import ObjectiveSense, VariableDomain, highs

from energy_trading.data.battery_model import BatterySpec
from energy_trading.data.optimization_input_trajectory import OptimizationInputTrajectory


@dataclass
class OptimizationResult:
    soc: dict[tuple[int, int, int], float]
    charge: dict[tuple[int, int, int], float]
    discharge: dict[tuple[int, int, int], float]


class IConstraint:
    """
    Abstract base for togglable constraints.
    """

    @abstractmethod
    def apply(self, model: highs.Model, builder: "ModelBuilder") -> None: ...


class FlowBalanceConstraint(IConstraint):
    def apply(self, model: highs.Model, builder: "ModelBuilder") -> None:
        """Flow balance constraint

        soc_next = soc_cur + charge * spec.eff_charge - discharge * (1.0 / spec.eff_discharge)

        Example:
            soc_next = 50 - 20 * (1/0.92) = 28.26


        Args:
            model (highs.Model): _description_
            builder (ModelBuilder): _description_
        """
        for s, forecast in enumerate(builder.forecasts):
            df = forecast.forecast_df.copy()
            for b, spec in enumerate(builder.batteries):
                for h in range(len(df) - 1):
                    soc_cur = builder.soc[(s, b, h)]
                    soc_next = builder.soc[(s, b, h + 1)]
                    charge = builder.charge[(s, b, h)]
                    discharge = builder.discharge[(s, b, h)]
                    expr = soc_next - soc_cur - spec.eff_charge * charge + (1.0 / spec.eff_discharge) * discharge
                    model.add_linear_constraint(expr, poi.Eq, 0.0, name=f"flow_s{s}_b{b}_h{h}")


class MutualExclusionConstraint(IConstraint):
    def apply(self, model: highs.Model, builder: "ModelBuilder") -> None:
        """Big M constraint for mutual exclusion

        Constraints:

            u is binary

            charge - M * u <= 0  # u = 1 => charge <= +inf ; u = 0 => charge <=0
            discharge + M * (u - 1) <= 0 # u = 1 discharge <= 0 ; u = 0 discharge <= +inf

            Case 1: u = 0
                => charge <=0
                => discharge <= +inf

            Case 2: u = 1
                => charge <= +inf
                => discharge <= 0

        Args:
            model (highs.Model): _description_
            builder (ModelBuilder): _description_
        """
        M_vals = [spec.max_charge_power_mw for spec in builder.batteries]
        M = max(M_vals) * 100 if M_vals else 0.0
        for key in builder.charge:
            charge = builder.charge[key]
            discharge = builder.discharge[key]
            u = builder.indicator[key]
            # charge <= M * u  --> charge - M*u <= 0
            model.add_linear_constraint(charge - M * u, poi.Leq, 0.0, name=f"charge_excl_{key}")
            # discharge <= M * (1-u) --> discharge + M*u <= M  --> discharge + M*u - M <= 0
            model.add_linear_constraint(discharge + M * u - M, poi.Leq, 0.0, name=f"discharge_excl_{key}")


class CycleLimitConstraint(IConstraint):
    def apply(self, model: highs.Model, builder: "ModelBuilder") -> None:
        """Constraint

        Args:
            model (highs.Model): _description_
            builder (ModelBuilder): _description_
        """
        # assume forecasts.freq is pandas offset (e.g., 'H')
        freq = pd.tseries.frequencies.to_offset(builder.forecasts[0].freq)
        periods_per_day = int(pd.Timedelta("1D") / freq)
        for s, forecast in enumerate(builder.forecasts):
            df = forecast.forecast_df.copy()
            for b, spec in enumerate(builder.batteries):
                if spec.max_cycles_per_day is None:
                    continue
                days = (len(df) + periods_per_day - 1) // periods_per_day
                for d in range(days):
                    start = d * periods_per_day
                    end = min((d + 1) * periods_per_day, len(df))
                    expr = sum(builder.charge[(s, b, h)] + builder.discharge[(s, b, h)] for h in range(start, end))
                    limit = 2 * spec.max_cycles_per_day * spec.capacity_mwh
                    model.add_linear_constraint(expr, poi.Leq, limit, name=f"cycles_s{s}_b{b}_day{d}")


class ModelBuilder:
    """
    Constructs a PyOptInterface highs.Model for battery dispatch.
    """

    def __init__(self, batteries: list[BatterySpec], forecasts: list[OptimizationInputTrajectory]):
        self.batteries = batteries
        self.forecasts = forecasts
        self.constraints: list[IConstraint] = []
        # dictionaries to hold variables
        self.soc: dict[tuple[int, int, int], poi.Variable] = {}
        self.charge: dict[tuple[int, int, int], poi.Variable] = {}
        self.discharge: dict[tuple[int, int, int], poi.Variable] = {}
        self.indicator: dict[tuple[int, int, int], poi.Variable] = {}

    def register_constraint(self, constraint: IConstraint) -> None:
        self.constraints.append(constraint)

    def build(self) -> highs.Model:
        model = highs.Model()
        # create variables
        for s, forecast in enumerate(self.forecasts):
            df = forecast.forecast_df.copy()
            for h, row in df.iterrows():
                price = row[forecast.quantity_name]
                for b, spec in enumerate(self.batteries):
                    key = (s, b, h)
                    # SOC variable with bounds
                    self.soc[key] = model.add_variable(
                        lb=spec.min_soc_mwh,
                        ub=spec.max_soc_mwh,
                        domain=VariableDomain.Continuous,
                        name=f"soc_{s}_{b}_{h}",
                    )
                    # charge/discharge variables
                    self.charge[key] = model.add_variable(
                        lb=0.0,
                        ub=spec.max_charge_power_mw,
                        domain=VariableDomain.Continuous,
                        name=f"charge_{s}_{b}_{h}",
                    )
                    self.discharge[key] = model.add_variable(
                        lb=0.0,
                        ub=spec.max_discharge_power_mw,
                        domain=VariableDomain.Continuous,
                        name=f"discharge_{s}_{b}_{h}",
                    )
                    # binary indicator for mutual exclusivity
                    self.indicator[key] = model.add_variable(
                        lb=0, ub=1, domain=VariableDomain.Binary, name=f"u_{s}_{b}_{h}"
                    )

        # --- Initial SOC constraints ---
        for s, forecast in enumerate(self.forecasts):
            for b, spec in enumerate(self.batteries):
                init_val = getattr(spec, "initial_soc_mwh", spec.min_soc_mwh)
                model.add_linear_constraint(self.soc[(s, b, 0)], poi.Eq, init_val, name=f"init_soc_s{s}_b{b}")

        # Set objective: maximize sum(discharge*price - charge*price)
        expr = None
        for s, forecast in enumerate(self.forecasts):
            df = forecast.forecast_df.copy()
            for h, row in df.iterrows():
                price = row[forecast.quantity_name]
                for b, _ in enumerate(self.batteries):
                    key = (s, b, h)
                    term = price * self.discharge[key] - price * self.charge[key]
                    expr = term if expr is None else expr + term

        expr = expr * 1 / (len(self.forecasts) * len(df) * len(self.batteries))
        model.set_objective(expr, ObjectiveSense.Maximize)

        # apply constraints
        for c in self.constraints:
            c.apply(model, self)

        return model


class BatteryOptimizer:
    """
    High-level interface to configure and solve dispatch model.
    """

    def __init__(self, batteries: list[BatterySpec], forecasts: list[OptimizationInputTrajectory]):
        self.builder = ModelBuilder(batteries, forecasts)

    def enable_flow_balance(self, on: bool = True) -> None:
        if on:
            self.builder.register_constraint(FlowBalanceConstraint())

    def enable_mutual_exclusion(self, on: bool = True) -> None:
        if on:
            self.builder.register_constraint(MutualExclusionConstraint())

    def enable_cycle_limit(self, on: bool = True) -> None:
        if on:
            self.builder.register_constraint(CycleLimitConstraint())

    def solve(self) -> OptimizationResult:
        model = self.builder.build()

        model.optimize()
        soc_res, ch_res, dis_res = {}, {}, {}
        for key, var in self.builder.soc.items():
            soc_res[key] = model.get_value(var)
        for key, var in self.builder.charge.items():
            ch_res[key] = model.get_value(var)
        for key, var in self.builder.discharge.items():
            dis_res[key] = model.get_value(var)
        return OptimizationResult(soc=soc_res, charge=ch_res, discharge=dis_res)
