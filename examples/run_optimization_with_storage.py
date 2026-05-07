"""
End-to-end optimization pipeline with CSV storage and plotting.

This script runs the optimization and saves results to structured CSV files,
then generates plots from the CSV data to demonstrate the new storage system.
"""

import logging
import matplotlib.pyplot as plt
from examples.run_optimization_e2e import setup_optimization_problem, run_optimization_comparison, analyze_results
from src.energy_trading.data.output_storage import OptimizationResultStorage
from src.energy_trading.plot.csv_plots import (
    plot_battery_operations_from_csv,
    plot_economic_analysis_from_csv,
    plot_performance_summary_from_csv,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Run optimization pipeline with CSV storage and plotting."""
    logger.info("🔋 Battery Optimization Pipeline with CSV Storage")
    logger.info("=" * 60)

    # Step 1: Setup optimization problem
    logger.info("🔄 Setting up optimization problem...")
    battery_specs, price_forecasts, setup_info = setup_optimization_problem(
        horizon_days=3,  # Smaller for testing
        battery_config="default",
    )

    # Step 2: Run optimization
    logger.info("🚀 Running optimization...")
    results = run_optimization_comparison(battery_specs, price_forecasts)

    # Step 3: Analyze results
    logger.info("📊 Analyzing results...")
    analysis = analyze_results(results, battery_specs, price_forecasts, setup_info)

    # Step 4: Save results to CSV
    logger.info("💾 Saving results to CSV files...")
    storage = OptimizationResultStorage(output_dir="data")

    vec_result = results["vectorized"]["result"]
    run_config = {
        "horizon_days": setup_info["horizon_days"],
        "battery_config": setup_info["battery_config"],
        "solve_time": results["vectorized"]["solve_time"],
        "optimizer_type": "vectorized",
        "objective_value": vec_result.objective_value,
    }

    run_id = storage.save_results(
        optimization_result=vec_result, batteries=battery_specs, forecasts=price_forecasts, run_config=run_config
    )

    logger.info(f"✅ Results saved with run_id: {run_id}")

    # Step 5: Load results from CSV and create plots
    logger.info("📈 Creating plots from CSV data...")
    csv_results = storage.load_results(run_id)

    # Generate plots from CSV data
    scenario = 0
    battery_id = 0

    # Battery Operations Plot
    logger.info("   • Creating battery operations plot...")
    fig1, _ = plot_battery_operations_from_csv(
        csv_results["battery_operations"],
        csv_results["price_data"],
        scenario=scenario,
        battery_id=battery_id,
        days_to_show=3,
    )
    fig1.savefig(f"data/{run_id}/battery_operations_from_csv.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Economic Analysis Plot
    logger.info("   • Creating economic analysis plot...")
    fig2, _ = plot_economic_analysis_from_csv(
        csv_results["economic_results"],
        csv_results["battery_operations"],
        csv_results["price_data"],
        scenario=scenario,
        battery_id=battery_id,
    )
    fig2.savefig(f"data/{run_id}/economic_analysis_from_csv.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # Performance Summary Plot
    logger.info("   • Creating performance summary plot...")
    fig3, _ = plot_performance_summary_from_csv(
        csv_results["performance_metrics"], scenario=scenario, battery_id=battery_id
    )
    fig3.savefig(f"data/{run_id}/performance_summary_from_csv.png", dpi=300, bbox_inches="tight")
    plt.close(fig3)

    logger.info("✅ All plots generated from CSV data!")
    logger.info(f"📁 Results and plots saved to: data/{run_id}/")

    # Summary
    logger.info("\n📋 Pipeline Summary:")
    logger.info(f"   • Run ID: {run_id}")
    logger.info(f"   • Objective Value: €{vec_result.objective_value:.2f}")
    logger.info(f"   • Optimization Time: {run_config['solve_time']:.3f}s")
    logger.info(f"   • Horizon: {setup_info['horizon_days']} days")
    logger.info(f"   • Battery: {battery_specs[0].name}")

    return {"run_id": run_id, "results": results, "csv_results": csv_results, "storage": storage}


if __name__ == "__main__":
    pipeline_results = main()
    logger.info("\n🎯 Pipeline complete! Check data/{run_id}/ for CSV files and plots.")
