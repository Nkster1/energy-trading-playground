"""
Portfolio-level plotting functions using abstracted utilities.

This module provides scalable visualization for battery fleets (10s-100s batteries)
with minimal code duplication by leveraging plot_utils abstractions.
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# import seaborn as sns  # Optional for enhanced heatmaps
from energy_trading.plot.plot_utils import (
    DataFilter,
    PlotAggregator,
    PlotConfig,
    PlotFormatter,
    PlotLogger,
    create_standard_subplots,
)

logger = logging.getLogger(__name__)


def plot_portfolio_aggregate_performance(
    operations_df: pd.DataFrame,
    economic_df: pd.DataFrame,
    price_df: pd.DataFrame,
    performance_df: pd.DataFrame,
    scenario: int = 0,
    days_to_show: int | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot aggregate portfolio performance using abstracted utilities.

    Efficiently scales to 100s of batteries by aggregating data first.
    """
    # Use abstracted aggregation
    portfolio_ops = PlotAggregator.aggregate_portfolio_operations(operations_df, scenario)
    portfolio_econ = PlotAggregator.aggregate_portfolio_economics(economic_df, scenario)

    # Apply time limits
    if days_to_show:
        portfolio_ops = DataFilter.limit_timesteps(portfolio_ops, days_to_show)
        portfolio_econ = DataFilter.limit_timesteps(portfolio_econ, days_to_show)

    n_batteries = operations_df[operations_df["scenario"] == scenario]["battery_id"].nunique()
    time_index = DataFilter.create_time_index(portfolio_ops["timestep"])
    price_values = price_df["price"].iloc[: len(portfolio_ops)].values

    # Create figure with larger size for portfolio
    fig, axes = create_standard_subplots(
        4, figsize=(16, 12), title=f"Portfolio Performance - {n_batteries} Batteries (Scenario {scenario})"
    )

    # Plot 1: Portfolio Power vs Price (with twin axis)
    ax_price = axes[0].twinx()
    PlotFormatter.add_power_bars(axes[0], time_index, portfolio_ops["charge_mw"], portfolio_ops["discharge_mw"])
    PlotFormatter.add_price_line(ax_price, time_index, price_values, alpha=0.8)

    axes[0].set_ylabel("Portfolio Power (MW)", color="blue")
    ax_price.set_ylabel("Price (€/MWh)", color="black")
    axes[0].set_title("Portfolio Power vs Market Price")

    # Combine legends
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax_price.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    # Plot 2: Portfolio SOC
    axes[1].plot(
        time_index,
        portfolio_ops["soc_mwh"],
        color="green",
        linewidth=2,
        label=f"Total Portfolio SOC ({n_batteries} batteries)",
    )
    axes[1].fill_between(time_index, 0, portfolio_ops["soc_mwh"], alpha=0.2, color="green")
    axes[1].set_ylabel("Total SOC (MWh)")
    axes[1].set_title("Portfolio State of Charge")
    axes[1].legend()

    # Plot 3: Cumulative Revenue
    cumulative_profit = portfolio_econ["net_profit_eur"].cumsum()
    axes[2].plot(time_index, cumulative_profit, color="green", linewidth=2.5, label="Net Profit")
    axes[2].set_ylabel("Cumulative Revenue (€)")
    axes[2].set_title("Portfolio Financial Performance")
    axes[2].legend()

    # Plot 4: Active Battery Count
    PlotFormatter.add_power_bars(axes[3], time_index, portfolio_ops["is_charging"], portfolio_ops["is_discharging"])
    axes[3].set_ylabel("Number of Active Batteries")
    axes[3].set_title("Portfolio Activity Distribution")
    axes[3].legend(["Batteries Charging", "Batteries Discharging"])

    # Apply consistent formatting
    all_axes = [axes[0], ax_price] + list(axes[1:])
    PlotFormatter.format_time_axis(all_axes, time_index, interval_hours=6)
    plt.tight_layout()

    # Log using abstracted logger with computed stats
    total_profit = portfolio_econ["net_profit_eur"].sum()
    total_capacity = portfolio_ops["soc_mwh"].max()
    portfolio_stats = PlotAggregator.get_battery_summary_stats(performance_df, scenario)
    PlotLogger.log_portfolio_summary(scenario, portfolio_stats, total_profit, total_capacity)

    return fig, axes


def plot_battery_fleet_heatmap(
    operations_df: pd.DataFrame, performance_df: pd.DataFrame, scenario: int = 0, max_batteries_show: int = 50
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create battery fleet heat map using abstracted utilities.

    Automatically samples batteries for large fleets to maintain readability.
    """
    # Filter and sample data
    ops_scenario = DataFilter.filter_scenario_battery(operations_df, scenario)
    perf_scenario = DataFilter.filter_scenario_battery(performance_df, scenario)

    battery_ids = sorted(ops_scenario["battery_id"].unique())
    n_batteries = len(battery_ids)

    # Sample for large fleets
    if n_batteries > max_batteries_show:
        logger.info(f"Sampling {max_batteries_show} batteries from {n_batteries} total")
        sampled_ids = np.random.choice(battery_ids, max_batteries_show, replace=False)
        battery_ids = sorted(sampled_ids)
        ops_scenario = ops_scenario[ops_scenario["battery_id"].isin(sampled_ids)]
        perf_scenario = perf_scenario[perf_scenario["battery_id"].isin(sampled_ids)]
        n_batteries = len(battery_ids)

    # Apply custom styling for heatmaps
    config = PlotConfig(figsize=(16, 12))
    config.apply()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"Battery Fleet Analysis - {n_batteries} Batteries (Scenario {scenario})", fontsize=16)

    # Create matrices for heatmaps
    max_timestep = ops_scenario["timestep"].max()
    timesteps = range(max_timestep + 1)

    # SOC Heat Map
    soc_matrix = np.zeros((n_batteries, len(timesteps)))
    activity_matrix = np.zeros((n_batteries, len(timesteps)))

    for i, bat_id in enumerate(battery_ids):
        bat_data = ops_scenario[ops_scenario["battery_id"] == bat_id]
        for _, row in bat_data.iterrows():
            timestep = int(row["timestep"])
            soc_matrix[i, timestep] = row["soc_mwh"]

            # Activity: positive for charge, negative for discharge
            if row["charge_mw"] > 0.1:
                activity_matrix[i, timestep] = row["charge_mw"]
            elif row["discharge_mw"] > 0.1:
                activity_matrix[i, timestep] = -row["discharge_mw"]

    # Plot heatmaps using matplotlib
    im1 = axes[0, 0].imshow(soc_matrix, cmap="Greens", aspect="auto", interpolation="nearest")
    axes[0, 0].set_title("SOC Heat Map (MWh)")
    axes[0, 0].set_ylabel("Battery ID")
    plt.colorbar(im1, ax=axes[0, 0])

    im2 = axes[0, 1].imshow(activity_matrix, cmap="RdBu", aspect="auto", interpolation="nearest")
    axes[0, 1].set_title("Power Activity Heat Map (MW)")
    plt.colorbar(im2, ax=axes[0, 1])

    # Performance distributions
    soc_util = perf_scenario["soc_utilization_pct"].values
    rt_eff = perf_scenario["round_trip_efficiency"].values * 100

    axes[1, 0].hist(soc_util, bins=20, alpha=0.7, color="orange", edgecolor="black")
    axes[1, 0].axvline(soc_util.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {soc_util.mean():.1f}%")
    axes[1, 0].set_xlabel("SOC Utilization (%)")
    axes[1, 0].set_ylabel("Number of Batteries")
    axes[1, 0].set_title("SOC Utilization Distribution")
    axes[1, 0].legend()

    axes[1, 1].hist(rt_eff, bins=20, alpha=0.7, color="purple", edgecolor="black")
    axes[1, 1].axvline(rt_eff.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {rt_eff.mean():.1f}%")
    axes[1, 1].set_xlabel("Round-trip Efficiency (%)")
    axes[1, 1].set_ylabel("Number of Batteries")
    axes[1, 1].set_title("Efficiency Distribution")
    axes[1, 1].legend()

    plt.tight_layout()

    # Log using abstracted utilities
    logger.info("Battery Fleet Heat Map Summary:")
    logger.info(f"  • {n_batteries} batteries analyzed")
    logger.info(f"  • SOC utilization: {soc_util.mean():.1f}% ± {soc_util.std():.1f}%")
    logger.info(f"  • Efficiency: {rt_eff.mean():.1f}% ± {rt_eff.std():.1f}%")

    return fig, axes


def plot_portfolio_kpi_dashboard(
    operations_df: pd.DataFrame, economic_df: pd.DataFrame, performance_df: pd.DataFrame, scenario: int = 0
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create compact KPI dashboard using abstracted components.

    Focuses on key portfolio metrics in a single view.
    """
    # Use abstracted aggregation and stats
    portfolio_stats = PlotAggregator.get_battery_summary_stats(performance_df, scenario)
    portfolio_econ = PlotAggregator.aggregate_portfolio_economics(economic_df, scenario)

    total_profit = portfolio_econ["net_profit_eur"].sum()
    n_batteries = portfolio_stats["n_batteries"]

    # Create compact dashboard
    config = PlotConfig(figsize=(14, 8))
    config.apply()

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    fig.suptitle(f"Portfolio KPI Dashboard - {n_batteries} Batteries (Scenario {scenario})", fontsize=14)

    # KPI Summary (top row, spans all columns)
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.axis("off")

    kpis = [
        ("Batteries", f"{n_batteries}", "units"),
        ("Total Profit", f"€{total_profit:.0f}", "portfolio"),
        ("Avg Efficiency", f"{portfolio_stats['avg_efficiency'] * 100:.0f}%", "round-trip"),
        ("Avg Utilization", f"{portfolio_stats['avg_utilization']:.0f}%", "SOC"),
        ("Total Cycles", f"{portfolio_stats['total_cycles']:.1f}", "equivalent"),
    ]

    for i, (label, value, unit) in enumerate(kpis):
        x_pos = (i + 0.5) / len(kpis)
        ax_kpi.text(x_pos, 0.7, value, ha="center", va="center", fontsize=20, fontweight="bold")
        ax_kpi.text(x_pos, 0.4, label, ha="center", va="center", fontsize=11, fontweight="bold")
        ax_kpi.text(x_pos, 0.1, unit, ha="center", va="center", fontsize=9, alpha=0.7)

    # Performance distributions (bottom row)
    perf_scenario = DataFilter.filter_scenario_battery(performance_df, scenario)

    # Profit distribution
    ax1 = fig.add_subplot(gs[1, 0])
    battery_profits = economic_df[economic_df["scenario"] == scenario].groupby("battery_id")["net_profit_eur"].sum()
    ax1.hist(battery_profits, bins=min(15, max(5, n_batteries // 5)), alpha=0.7, color="green")
    ax1.set_title("Profit Distribution")
    ax1.set_xlabel("Battery Profit (€)")

    # Utilization distribution
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.hist(perf_scenario["soc_utilization_pct"], bins=15, alpha=0.7, color="orange")
    ax2.set_title("SOC Utilization")
    ax2.set_xlabel("Utilization (%)")

    # Efficiency distribution
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.hist(perf_scenario["round_trip_efficiency"] * 100, bins=15, alpha=0.7, color="purple")
    ax3.set_title("RT Efficiency")
    ax3.set_xlabel("Efficiency (%)")

    plt.tight_layout()

    # Log summary
    logger.info("Portfolio KPI Summary:")
    logger.info(f"  • {n_batteries} batteries, €{total_profit:.0f} total profit")
    logger.info(f"  • {portfolio_stats['avg_efficiency'] * 100:.1f}% avg efficiency")
    logger.info(f"  • {portfolio_stats['avg_utilization']:.1f}% avg utilization")

    return fig, fig.get_axes()
