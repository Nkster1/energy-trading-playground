"""
Energy trading visualization and plotting module.

This module provides comprehensive visualization tools for battery optimization
results, including single battery analysis, portfolio-level analysis, and
scalable fleet visualization using abstracted utilities.
"""

from energy_trading.plot.analysis_plots import (
    create_summary_dashboard,
    plot_battery_operation,
    plot_economic_analysis,
    plot_efficiency_analysis,
    plot_optimizer_comparison,
)
from energy_trading.plot.csv_plots import (
    plot_battery_operations_from_csv,
    plot_economic_analysis_from_csv,
    plot_performance_summary_from_csv,
)
from energy_trading.plot.plot_utils import (
    DataFilter,
    PlotAggregator,
    PlotConfig,
    PlotFormatter,
    PlotLogger,
    plot_basic_battery_operations,
)
from energy_trading.plot.portfolio_plots import (
    plot_battery_fleet_heatmap,
    plot_portfolio_aggregate_performance,
    plot_portfolio_kpi_dashboard,
)

__all__ = [
    # Direct plotting from optimization results
    "plot_battery_operation",
    "plot_economic_analysis",
    "plot_efficiency_analysis",
    "plot_optimizer_comparison",
    "create_summary_dashboard",
    # CSV-based plotting
    "plot_battery_operations_from_csv",
    "plot_economic_analysis_from_csv",
    "plot_performance_summary_from_csv",
    # Portfolio-level plotting (scalable to 100s of batteries)
    "plot_portfolio_aggregate_performance",
    "plot_battery_fleet_heatmap",
    "plot_portfolio_kpi_dashboard",
    # Abstracted utilities for custom plots
    "plot_basic_battery_operations",
    "PlotConfig",
    "DataFilter",
    "PlotAggregator",
    "PlotFormatter",
    "PlotLogger",
]
