"""
Flexible output storage system for battery optimization results.

This module provides a structured way to save optimization results to CSV files
that can accommodate future extensions based on the literature review requirements.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from energy_trading.types import BatterySpec, OptimizationInput
from energy_trading.optimization.battery_optimizer import OptimizationResult

logger = logging.getLogger(__name__)


class OptimizationResultStorage:
    """
    Handles saving and loading optimization results in a structured CSV format.

    Designed to be extensible for future requirements from literature review:
    - Stochastic optimization scenarios
    - Multiple batteries
    - Risk metrics
    - Advanced degradation modeling
    - Performance comparisons
    """

    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def save_results(
        self,
        optimization_result: OptimizationResult,
        batteries: list[BatterySpec],
        forecasts: list[OptimizationInput],
        run_config: dict[str, Any],
        run_id: str | None = None,
    ) -> str:
        """
        Save optimization results to structured CSV files.

        Args:
            optimization_result: Results from vectorized optimizer
            batteries: List of battery specifications
            forecasts: List of price forecasts
            run_config: Configuration parameters for this run
            run_id: Optional run identifier (auto-generated if None)

        Returns:
            str: Run ID for this optimization
        """
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        run_dir = self.output_dir / run_id
        run_dir.mkdir(exist_ok=True)

        logger.info(f"Saving optimization results to {run_dir}")

        # 1. Save battery operations (core time series data)
        self._save_battery_operations(optimization_result, batteries, forecasts, run_dir, run_id)

        # 2. Save economic results
        self._save_economic_results(optimization_result, batteries, forecasts, run_dir, run_id)

        # 3. Save performance metrics
        self._save_performance_metrics(optimization_result, batteries, forecasts, run_dir, run_id)

        # 4. Save run metadata
        self._save_run_metadata(optimization_result, batteries, forecasts, run_config, run_dir, run_id)

        # 5. Save price data
        self._save_price_data(forecasts, run_dir, run_id)

        logger.info(f"Results saved to: {run_dir}")
        return run_id

    def _save_battery_operations(
        self,
        result: OptimizationResult,
        batteries: list[BatterySpec],
        forecasts: list[OptimizationInput],
        run_dir: Path,
        run_id: str,
    ):
        """Save core battery operations data."""
        operations_data = []

        n_scenarios, n_batteries, n_hours = result.soc.shape

        for scenario in range(n_scenarios):
            for bat_idx, battery in enumerate(batteries):
                for hour in range(n_hours):
                    operations_data.append({
                        "run_id": run_id,
                        "scenario": scenario,
                        "battery_id": bat_idx,
                        "battery_name": battery.name,
                        "timestep": hour,
                        "soc_mwh": result.soc[scenario, bat_idx, hour],
                        "charge_mw": result.charge[scenario, bat_idx, hour],
                        "discharge_mw": result.discharge[scenario, bat_idx, hour],
                        "is_charging": 1 if result.charge[scenario, bat_idx, hour] > 0.01 else 0,
                        "is_discharging": 1 if result.discharge[scenario, bat_idx, hour] > 0.01 else 0,
                        # Future extensions placeholders
                        "degradation_cost": 0.0,  # For advanced degradation models
                        "cycle_count": 0.0,  # For cycle counting algorithms
                        "temperature": None,  # For thermal modeling
                        "efficiency_actual": None,  # For dynamic efficiency modeling
                    })

        df = pd.DataFrame(operations_data)
        df.to_csv(run_dir / "battery_operations.csv", index=False)
        logger.debug(f"Saved battery operations data: {len(operations_data)} records")

    def _save_economic_results(
        self,
        result: OptimizationResult,
        batteries: list[BatterySpec],
        forecasts: list[OptimizationInput],
        run_dir: Path,
        run_id: str,
    ):
        """Save economic analysis data."""
        economic_data = []

        n_scenarios, n_batteries, n_hours = result.soc.shape
        forecast = forecasts[0]  # Assuming single forecast for now
        prices = forecast.trajectories[0].prices

        for scenario in range(n_scenarios):
            for bat_idx, battery in enumerate(batteries):
                for hour in range(min(n_hours, len(prices))):
                    charge_power = result.charge[scenario, bat_idx, hour]
                    discharge_power = result.discharge[scenario, bat_idx, hour]
                    price = prices[hour]

                    # Calculate costs and revenues
                    charge_cost = charge_power * price
                    discharge_revenue = discharge_power * price
                    net_revenue = discharge_revenue - charge_cost

                    # Degradation cost
                    total_power = charge_power + discharge_power
                    degradation_cost = (
                        total_power * battery.degradation_cost_per_mwh if battery.degradation_cost_per_mwh else 0.0
                    )

                    economic_data.append({
                        "run_id": run_id,
                        "scenario": scenario,
                        "battery_id": bat_idx,
                        "battery_name": battery.name,
                        "timestep": hour,
                        "price_eur_mwh": price,
                        "charge_cost_eur": charge_cost,
                        "discharge_revenue_eur": discharge_revenue,
                        "net_revenue_eur": net_revenue,
                        "degradation_cost_eur": degradation_cost,
                        "net_profit_eur": net_revenue - degradation_cost,
                        # Future extensions
                        "risk_penalty": 0.0,  # For risk-averse optimization
                        "grid_fees": 0.0,  # For grid tariff modeling
                        "tax_impact": 0.0,  # For taxation modeling
                        "carbon_cost": 0.0,  # For carbon pricing
                    })

        df = pd.DataFrame(economic_data)
        df.to_csv(run_dir / "economic_results.csv", index=False)
        logger.debug(f"Saved economic results data: {len(economic_data)} records")

    def _save_performance_metrics(
        self,
        result: OptimizationResult,
        batteries: list[BatterySpec],
        forecasts: list[OptimizationInput],
        run_dir: Path,
        run_id: str,
    ):
        """Save performance and efficiency metrics."""
        performance_data = []

        n_scenarios, n_batteries, n_hours = result.soc.shape

        for scenario in range(n_scenarios):
            for bat_idx, battery in enumerate(batteries):
                # Calculate aggregated metrics for this battery
                soc_values = result.soc[scenario, bat_idx, :]
                charge_values = result.charge[scenario, bat_idx, :]
                discharge_values = result.discharge[scenario, bat_idx, :]

                total_charge = charge_values.sum()
                total_discharge = discharge_values.sum()
                round_trip_eff = total_discharge / total_charge if total_charge > 0 else 0

                soc_utilization = (soc_values.max() - soc_values.min()) / battery.capacity_mwh
                avg_soc = soc_values.mean()

                cycles = total_discharge / battery.capacity_mwh

                performance_data.append({
                    "run_id": run_id,
                    "scenario": scenario,
                    "battery_id": bat_idx,
                    "battery_name": battery.name,
                    "total_charge_mwh": total_charge,
                    "total_discharge_mwh": total_discharge,
                    "round_trip_efficiency": round_trip_eff,
                    "theoretical_efficiency": battery.eff_charge * battery.eff_discharge,
                    "equivalent_cycles": cycles,
                    "avg_soc_mwh": avg_soc,
                    "soc_utilization_pct": soc_utilization * 100,
                    "max_charge_power_used_mw": charge_values.max(),
                    "max_discharge_power_used_mw": discharge_values.max(),
                    "power_utilization_charge_pct": (charge_values.max() / battery.max_charge_power_mw) * 100,
                    "power_utilization_discharge_pct": (discharge_values.max() / battery.max_discharge_power_mw) * 100,
                    # Future extensions
                    "capacity_fade_pct": 0.0,  # For degradation tracking
                    "calendar_aging_days": 0.0,  # For calendar aging
                    "thermal_stress_index": 0.0,  # For thermal modeling
                    "voltage_stress_index": 0.0,  # For voltage stress
                })

        df = pd.DataFrame(performance_data)
        df.to_csv(run_dir / "performance_metrics.csv", index=False)
        logger.debug(f"Saved performance metrics: {len(performance_data)} records")

    def _save_run_metadata(
        self,
        result: OptimizationResult,
        batteries: list[BatterySpec],
        forecasts: list[OptimizationInput],
        run_config: dict[str, Any],
        run_dir: Path,
        run_id: str,
    ):
        """Save run configuration and metadata."""
        metadata = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "objective_value": result.objective_value,
            "n_scenarios": result.soc.shape[0],
            "n_batteries": result.soc.shape[1],
            "n_timesteps": result.soc.shape[2],
            "horizon_hours": result.soc.shape[2],
            "solver_status": "optimal",  # Could be extended
            "solve_time_seconds": run_config.get("solve_time", 0.0),
            "battery_configs": [battery.name for battery in batteries],
            "forecast_type": f"OptimizationInput(n_scenarios={forecasts[0].n_scenarios})" if forecasts else "unknown",
            # Configuration parameters
            **run_config,
        }

        df = pd.DataFrame([metadata])
        df.to_csv(run_dir / "run_metadata.csv", index=False)
        logger.debug("Saved run metadata")

    def _save_price_data(self, forecasts: list[OptimizationInput], run_dir: Path, run_id: str):
        """Save price forecast data."""
        if not forecasts:
            return

        price_data = []
        for forecast_idx, forecast in enumerate(forecasts):
            for traj_idx, traj in enumerate(forecast.trajectories):
                df = pd.DataFrame({"ds": traj.ds, forecast.quantity_name: traj.prices})
                df["run_id"] = run_id
                df["forecast_id"] = forecast_idx
                df["scenario"] = traj_idx
                df["timestep"] = range(len(df))
                price_data.append(df)

        combined_df = pd.concat(price_data, ignore_index=True)
        combined_df.to_csv(run_dir / "price_data.csv", index=False)
        logger.debug(f"Saved price data: {len(combined_df)} records")

    def load_results(self, run_id: str) -> dict[str, pd.DataFrame]:
        """
        Load optimization results from CSV files.

        Args:
            run_id: Run identifier to load

        Returns:
            Dict containing all result dataframes
        """
        run_dir = self.output_dir / run_id
        if not run_dir.exists():
            raise FileNotFoundError(f"Run {run_id} not found in {self.output_dir}")

        results = {}

        # Load all CSV files
        csv_files = [
            "battery_operations.csv",
            "economic_results.csv",
            "performance_metrics.csv",
            "run_metadata.csv",
            "price_data.csv",
        ]

        for csv_file in csv_files:
            file_path = run_dir / csv_file
            if file_path.exists():
                key = csv_file.replace(".csv", "")
                results[key] = pd.read_csv(file_path)
                logger.debug(f"Loaded {key}: {len(results[key])} records")

        logger.info(f"Loaded results for run {run_id}")
        return results

    def list_runs(self) -> list[str]:
        """List all available runs."""
        if not self.output_dir.exists():
            return []

        runs = []
        for path in self.output_dir.iterdir():
            if path.is_dir() and (path / "run_metadata.csv").exists():
                runs.append(path.name)

        return sorted(runs, reverse=True)  # Most recent first
