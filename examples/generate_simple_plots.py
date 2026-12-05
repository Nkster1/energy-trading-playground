"""
Generate core analysis plots for battery optimization results.

Simplified version that focuses on working visualizations.
"""

import matplotlib.pyplot as plt
from examples.run_optimization_e2e import main
from energy_trading.plot.analysis_plots import (
    plot_battery_operation,
    plot_economic_analysis,
    plot_efficiency_analysis,
)


def generate_core_plots():
    """Generate core analysis plots for the optimization results."""
    print("🎨 Generating core analysis plots...")

    # Run the optimization pipeline
    print("🔄 Running optimization pipeline...")
    pipeline_results = main()

    # Extract results
    vec_result = pipeline_results["results"]["vectorized"]["result"]
    price_forecast = pipeline_results["price_forecasts"][0]
    battery_spec = pipeline_results["battery_specs"][0]

    print("📊 Creating core analysis plots...")

    # 1. Battery Operation Analysis
    print("   • Battery operation analysis...")
    fig1, _ = plot_battery_operation(vec_result, price_forecast, battery_spec)
    fig1.savefig("battery_operation_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # 2. Economic Analysis
    print("   • Economic analysis...")
    fig2, _ = plot_economic_analysis(vec_result, price_forecast, battery_spec)
    fig2.savefig("economic_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # 3. Efficiency Analysis
    print("   • Efficiency analysis...")
    fig3, _ = plot_efficiency_analysis(vec_result, price_forecast, battery_spec)
    fig3.savefig("efficiency_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig3)

    print("✅ Core analysis plots generated successfully!")
    print("📁 Generated files:")
    print("   • battery_operation_analysis.png")
    print("   • economic_analysis.png")
    print("   • efficiency_analysis.png")

    return pipeline_results


if __name__ == "__main__":
    results = generate_core_plots()
    print("\n🎯 Analysis complete! Check the generated PNG files for insights.")
