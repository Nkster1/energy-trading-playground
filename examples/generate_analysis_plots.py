"""
Generate analysis and debugging plots for battery optimization results.

This script runs the optimization and creates comprehensive visualizations
to understand model behavior, performance, and economic insights.
"""

import matplotlib.pyplot as plt
from examples.run_optimization_e2e import main
from energy_trading.plot.analysis_plots import (
    plot_battery_operation,
    plot_economic_analysis,
    plot_efficiency_analysis,
    plot_optimizer_comparison,
    create_summary_dashboard,
)


def generate_all_plots():
    """Generate all analysis plots for the optimization results."""
    print("🎨 Generating comprehensive analysis plots...")

    # Run the optimization pipeline
    print("🔄 Running optimization pipeline...")
    pipeline_results = main()

    # Extract results
    vec_result = pipeline_results["results"]["vectorized"]["result"]
    price_forecast = pipeline_results["price_forecasts"][0]
    battery_spec = pipeline_results["battery_specs"][0]
    setup_info = pipeline_results["setup_info"]
    all_results = pipeline_results["results"]

    print("📊 Creating analysis plots...")

    # 1. Battery Operation Analysis
    print("   • Battery operation analysis...")
    fig1, _ = plot_battery_operation(vec_result, price_forecast, battery_spec)
    fig1.savefig("battery_operation_analysis.png", dpi=300, bbox_inches="tight")

    # 2. Economic Analysis
    print("   • Economic analysis...")
    fig2, _ = plot_economic_analysis(vec_result, price_forecast, battery_spec)
    fig2.savefig("economic_analysis.png", dpi=300, bbox_inches="tight")

    # 3. Efficiency Analysis
    print("   • Efficiency analysis...")
    fig3, _ = plot_efficiency_analysis(vec_result, price_forecast, battery_spec)
    fig3.savefig("efficiency_analysis.png", dpi=300, bbox_inches="tight")

    # 4. Optimizer Comparison
    print("   • Optimizer comparison...")
    orig_result = pipeline_results["results"]["original"]["result"]
    fig4, _ = plot_optimizer_comparison(orig_result, vec_result, price_forecast, battery_spec)
    fig4.savefig("optimizer_comparison.png", dpi=300, bbox_inches="tight")

    # 5. Summary Dashboard
    print("   • Creating summary dashboard...")
    fig5, _ = create_summary_dashboard(vec_result, price_forecast, battery_spec, all_results)
    fig5.savefig("summary_dashboard.png", dpi=300, bbox_inches="tight")

    # Close all figures to save memory
    plt.close("all")

    print("✅ All analysis plots generated successfully!")
    print("📁 Generated files:")
    print("   • battery_operation_analysis.png")
    print("   • economic_analysis.png")
    print("   • efficiency_analysis.png")
    print("   • optimizer_comparison.png")
    print("   • summary_dashboard.png")

    return pipeline_results


if __name__ == "__main__":
    results = generate_all_plots()
    print("\n🎯 Analysis complete! Check the generated PNG files for insights.")
