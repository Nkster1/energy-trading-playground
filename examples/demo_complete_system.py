"""
Comprehensive demonstration of the complete battery optimization system.

This script showcases:
1. Modular plot structure in src/energy_trading/plot/
2. Flexible CSV output storage system in data/
3. CSV-based plotting capabilities
4. Future-extensible data formats for literature review requirements
"""

import logging
import pandas as pd
from pathlib import Path

from examples.run_optimization_e2e import setup_optimization_problem, run_optimization_comparison
from src.energy_trading.data.output_storage import OptimizationResultStorage
from src.energy_trading.data.battery_model import BatterySpec
from src.energy_trading.plot import (
    plot_battery_operations_from_csv,
    plot_economic_analysis_from_csv,
    plot_performance_summary_from_csv,
    plot_portfolio_aggregate_performance,
    plot_battery_fleet_heatmap,
    plot_portfolio_kpi_dashboard,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_multi_battery_portfolio():
    """Create a multi-battery portfolio for testing."""
    logger.info("🔋 Creating multi-battery portfolio...")

    # Get base setup
    _, price_forecasts, setup_info = setup_optimization_problem(horizon_days=2, battery_config="default")

    # Create a diverse battery portfolio
    battery_specs = [
        # 3 standard batteries
        BatterySpec(
            name="Standard_Battery_4h_1",
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=5,
            max_soc_mwh=95,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=2.5,
            eff_charge=0.95,
            eff_discharge=0.95,
        ),
        BatterySpec(
            name="Standard_Battery_4h_2",
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=5,
            max_soc_mwh=95,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=2.5,
            eff_charge=0.95,
            eff_discharge=0.95,
        ),
        BatterySpec(
            name="Standard_Battery_4h_3",
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=5,
            max_soc_mwh=95,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=2.5,
            eff_charge=0.95,
            eff_discharge=0.95,
        ),
        # 2 large batteries
        BatterySpec(
            name="Large_Battery_8h_1",
            capacity_mwh=200,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=190,
            initial_soc_mwh=100,
            degradation_cost_per_mwh=3.0,
            eff_charge=0.93,
            eff_discharge=0.93,
        ),
        BatterySpec(
            name="Large_Battery_8h_2",
            capacity_mwh=200,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=190,
            initial_soc_mwh=100,
            degradation_cost_per_mwh=3.0,
            eff_charge=0.93,
            eff_discharge=0.93,
        ),
        # 2 fast batteries
        BatterySpec(
            name="Fast_Battery_2h_1",
            capacity_mwh=50,
            max_charge_power_mw=50,
            max_discharge_power_mw=50,
            min_soc_mwh=2,
            max_soc_mwh=48,
            initial_soc_mwh=25,
            degradation_cost_per_mwh=4.0,
            eff_charge=0.90,
            eff_discharge=0.90,
        ),
        BatterySpec(
            name="Fast_Battery_2h_2",
            capacity_mwh=50,
            max_charge_power_mw=50,
            max_discharge_power_mw=50,
            min_soc_mwh=2,
            max_soc_mwh=48,
            initial_soc_mwh=25,
            degradation_cost_per_mwh=4.0,
            eff_charge=0.90,
            eff_discharge=0.90,
        ),
    ]

    logger.info(f"✅ Created portfolio with {len(battery_specs)} batteries:")
    for i, battery in enumerate(battery_specs):
        logger.info(f"   {i}: {battery.name} ({battery.capacity_mwh} MWh)")

    return battery_specs, price_forecasts, setup_info


def demonstrate_complete_workflow():
    """Demonstrate the complete workflow from optimization to visualization."""
    logger.info("🚀 Demonstrating Complete Battery Portfolio Optimization System")
    logger.info("=" * 65)

    # Step 1: Create multi-battery portfolio and run optimization
    logger.info("🔋 Creating and optimizing multi-battery portfolio...")

    storage = OptimizationResultStorage(output_dir="data")

    # Create multi-battery portfolio
    battery_specs, price_forecasts, setup_info = create_multi_battery_portfolio()

    # Run optimization
    logger.info("🚀 Running portfolio optimization...")
    results = run_optimization_comparison(battery_specs, price_forecasts)
    vec_result = results["vectorized"]["result"]

    # Save to CSV
    run_config = {
        "horizon_days": setup_info["horizon_days"],
        "battery_config": "multi_battery_portfolio",
        "solve_time": results["vectorized"]["solve_time"],
        "optimizer_type": "vectorized",
        "objective_value": vec_result.objective_value,
        "n_batteries": len(battery_specs),
        "total_capacity_mwh": sum(b.capacity_mwh for b in battery_specs),
        "total_power_mw": sum(b.max_charge_power_mw for b in battery_specs),
    }

    run_id = storage.save_results(
        optimization_result=vec_result, batteries=battery_specs, forecasts=price_forecasts, run_config=run_config
    )

    logger.info(f"✅ Portfolio optimization completed!")
    logger.info(f"   • Run ID: {run_id}")
    logger.info(f"   • {len(battery_specs)} batteries optimized")
    logger.info(f"   • Total capacity: {sum(b.capacity_mwh for b in battery_specs):.0f} MWh")
    logger.info(f"   • Total power: {sum(b.max_charge_power_mw for b in battery_specs):.0f} MW")
    logger.info(f"   • Objective value: €{vec_result.objective_value:.2f}")

    # Step 2: Load and analyze CSV data
    logger.info("\n📊 Analyzing portfolio CSV data structure...")
    csv_data = storage.load_results(run_id)

    logger.info(f"   • Loaded portfolio run {run_id} with {len(csv_data)} CSV files:")
    for filename, df in csv_data.items():
        logger.info(f"     - {filename}.csv: {len(df)} records, {len(df.columns)} columns")

    # Show multi-battery structure
    n_batteries = csv_data["battery_operations"]["battery_id"].nunique()
    n_timesteps = csv_data["battery_operations"]["timestep"].nunique()
    logger.info(f"   • Portfolio structure: {n_batteries} batteries, {n_timesteps} timesteps")

    battery_names = csv_data["battery_operations"].groupby("battery_id")["battery_name"].first()
    logger.info("   • Battery composition:")
    for bat_id, name in battery_names.items():
        logger.info(f"     Battery {bat_id}: {name}")

    # Step 3: Generate multi-battery portfolio plots
    logger.info("\n🎨 Generating multi-battery portfolio plots...")
    run_dir = Path(f"data/{run_id}")
    scenario = 0

    # Portfolio Aggregate Performance
    logger.info("   • Portfolio aggregate performance...")
    fig1, _ = plot_portfolio_aggregate_performance(
        csv_data["battery_operations"],
        csv_data["economic_results"],
        csv_data["price_data"],
        csv_data["performance_metrics"],
        scenario=scenario,
        days_to_show=2,
    )
    fig1.savefig(run_dir / "portfolio_aggregate_performance.png", dpi=300, bbox_inches="tight")

    # Battery Fleet Heatmap
    logger.info("   • Battery fleet heatmap...")
    fig2, _ = plot_battery_fleet_heatmap(
        csv_data["battery_operations"], csv_data["performance_metrics"], scenario=scenario, max_batteries_show=20
    )
    fig2.savefig(run_dir / "battery_fleet_heatmap.png", dpi=300, bbox_inches="tight")

    # Portfolio KPI Dashboard
    logger.info("   • Portfolio KPI dashboard...")
    fig3, _ = plot_portfolio_kpi_dashboard(
        csv_data["battery_operations"], csv_data["economic_results"], csv_data["performance_metrics"], scenario=scenario
    )
    fig3.savefig(run_dir / "portfolio_kpi_dashboard.png", dpi=300, bbox_inches="tight")

    # Individual battery examples (first 3 batteries)
    logger.info("   • Individual battery examples...")
    for battery_id in range(min(3, n_batteries)):
        battery_name = battery_names[battery_id].replace("/", "_")  # Safe filename

        fig4, _ = plot_battery_operations_from_csv(
            csv_data["battery_operations"],
            csv_data["price_data"],
            scenario=scenario,
            battery_id=battery_id,
            days_to_show=2,
        )
        fig4.savefig(run_dir / f"battery_{battery_id}_{battery_name}_operations.png", dpi=300, bbox_inches="tight")

    # Close all figures
    import matplotlib.pyplot as plt

    plt.close("all")

    # Step 4: Portfolio analysis
    logger.info("\n📈 Multi-battery portfolio analysis...")

    # Aggregate portfolio metrics
    total_profit = csv_data["economic_results"]["net_profit_eur"].sum()
    total_capacity = sum(b.capacity_mwh for b in battery_specs)
    total_power = sum(b.max_charge_power_mw for b in battery_specs)

    # Per-battery performance
    battery_profits = csv_data["economic_results"].groupby("battery_id")["net_profit_eur"].sum()
    battery_performance = csv_data["performance_metrics"]

    logger.info(f"   • Portfolio totals:")
    logger.info(f"     - Total profit: €{total_profit:.2f}")
    logger.info(f"     - Total capacity: {total_capacity:.0f} MWh")
    logger.info(f"     - Total power: {total_power:.0f} MW")
    logger.info(f"     - Profit per MWh: €{total_profit / total_capacity:.2f}/MWh")

    logger.info(f"   • Per-battery performance:")
    for bat_id in range(len(battery_specs)):
        profit = battery_profits.iloc[bat_id] if bat_id < len(battery_profits) else 0
        perf = battery_performance.iloc[bat_id] if bat_id < len(battery_performance) else {}
        name = battery_names[bat_id] if bat_id in battery_names else f"Battery_{bat_id}"
        efficiency = perf.get("round_trip_efficiency", 0) * 100 if isinstance(perf, pd.Series) else 0
        logger.info(f"     - {name}: €{profit:.0f} profit, {efficiency:.1f}% efficiency")

    # Save portfolio summary
    portfolio_summary = {
        "run_id": run_id,
        "n_batteries": n_batteries,
        "total_profit_eur": total_profit,
        "total_capacity_mwh": total_capacity,
        "total_power_mw": total_power,
        "profit_per_mwh": total_profit / total_capacity,
        "battery_composition": dict(battery_names),
    }

    portfolio_df = pd.DataFrame([portfolio_summary])
    portfolio_df.to_csv("data/portfolio_summary.csv", index=False)

    # Step 5: Show extensibility for future features
    logger.info("\n🔮 Future extensibility demonstration...")
    logger.info("   • CSV structure ready for literature review extensions:")
    logger.info("     - ✅ Multi-battery portfolios (demonstrated)")
    logger.info("     - Stochastic optimization (multiple scenarios)")
    logger.info("     - Advanced degradation modeling (temperature, cycle counting)")
    logger.info("     - Risk management (risk penalties, carbon costs)")
    logger.info("     - Grid services (frequency regulation, reserves)")

    # Show available runs
    all_runs = storage.list_runs()
    logger.info(f"\n📁 Available runs in data directory: {len(all_runs)}")
    for run in all_runs[-3:]:  # Show last 3
        try:
            metadata = pd.read_csv(f"data/{run}/run_metadata.csv")
            config = (
                metadata.get("battery_config", ["unknown"]).iloc[0]
                if "battery_config" in metadata.columns
                else "unknown"
            )
            obj_val = metadata.get("objective_value", [0]).iloc[0] if "objective_value" in metadata.columns else 0
            logger.info(f"   • {run}: {config}, €{obj_val:.2f}")
        except:
            logger.info(f"   • {run}: (metadata unavailable)")

    logger.info("\n✅ Multi-battery portfolio demonstration finished!")
    logger.info(f"📊 Generated 1 portfolio optimization with {len(battery_specs)} batteries")
    logger.info(f"🎨 Created 6+ plots including portfolio-level visualizations")
    logger.info("📁 All results saved with scalable CSV structure")
    logger.info(f"💰 Portfolio total profit: €{total_profit:.2f}")

    return {
        "run_id": run_id,
        "battery_specs": battery_specs,
        "total_profit": total_profit,
        "csv_data": csv_data,
        "storage": storage,
    }


if __name__ == "__main__":
    results = demonstrate_complete_workflow()
    logger.info("\n🎯 Demo complete! Check data/ directory for all results and plots.")
