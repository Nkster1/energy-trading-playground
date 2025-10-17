"""
CSV-based plotting functions for battery optimization results.

This module provides plotting functions that read optimization results from
CSV files saved by the OptimizationResultStorage system.
"""

import logging
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def setup_plot_style():
    """Set up consistent plot styling for all visualizations."""
    plt.style.use("default")
    plt.rcParams.update({
        "figure.figsize": (12, 8),
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
    })


def plot_battery_operations_from_csv(
    operations_df: pd.DataFrame,
    price_df: pd.DataFrame,
    scenario: int = 0,
    battery_id: int = 0,
    days_to_show: int | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot battery operations from CSV data.

    Args:
        operations_df: Battery operations DataFrame from CSV
        price_df: Price data DataFrame from CSV
        scenario: Scenario index to plot
        battery_id: Battery ID to plot
        days_to_show: Number of days to show (None for all)

    Returns:
        tuple: (figure, axes) objects
    """
    setup_plot_style()

    # Filter data for specific scenario and battery
    ops_filtered = operations_df[
        (operations_df["scenario"] == scenario) & (operations_df["battery_id"] == battery_id)
    ].copy()

    if ops_filtered.empty:
        raise ValueError(f"No data found for scenario {scenario}, battery {battery_id}")

    # Sort by timestep
    ops_filtered = ops_filtered.sort_values("timestep")

    # Limit to specified days
    if days_to_show:
        max_timestep = days_to_show * 24
        ops_filtered = ops_filtered[ops_filtered["timestep"] < max_timestep]

    # Create time index (assuming hourly data)
    base_time = datetime(2024, 1, 1)  # Arbitrary start date
    time_index = [base_time + timedelta(hours=int(h)) for h in ops_filtered["timestep"]]

    # Get corresponding price data
    price_values = price_df["price"].iloc[: len(ops_filtered)].values

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    battery_name = (
        ops_filtered["battery_name"].iloc[0] if "battery_name" in ops_filtered.columns else f"Battery_{battery_id}"
    )
    fig.suptitle(f"Battery Operations Analysis - {battery_name} (Scenario {scenario})", fontsize=14)

    # Plot 1: Price with charging/discharging periods
    axes[0].plot(time_index, price_values, color="black", linewidth=1, label="Price")
    axes[0].set_ylabel("Price (€/MWh)")
    axes[0].set_title("Electricity Prices with Battery Operations")

    # Highlight charging and discharging periods
    charge_mask = ops_filtered["is_charging"].values == 1
    discharge_mask = ops_filtered["is_discharging"].values == 1

    if charge_mask.any():
        y_min, y_max = axes[0].get_ylim()
        axes[0].fill_between(
            time_index, y_min, y_max, where=charge_mask, alpha=0.2, color="blue", label="Charging periods"
        )
    if discharge_mask.any():
        y_min, y_max = axes[0].get_ylim()
        axes[0].fill_between(
            time_index, y_min, y_max, where=discharge_mask, alpha=0.2, color="red", label="Discharging periods"
        )

    axes[0].legend()

    # Plot 2: Charge/Discharge Power
    axes[1].bar(
        time_index,
        ops_filtered["charge_mw"],
        width=timedelta(minutes=45),
        color="blue",
        alpha=0.7,
        label="Charge Power",
    )
    axes[1].bar(
        time_index,
        -ops_filtered["discharge_mw"],
        width=timedelta(minutes=45),
        color="red",
        alpha=0.7,
        label="Discharge Power",
    )

    # Add power limits if available in metadata
    max_charge = ops_filtered["charge_mw"].max()
    max_discharge = ops_filtered["discharge_mw"].max()
    if max_charge > 0:
        axes[1].axhline(y=max_charge, color="blue", linestyle="--", alpha=0.5, label="Max Charge")
    if max_discharge > 0:
        axes[1].axhline(y=-max_discharge, color="red", linestyle="--", alpha=0.5, label="Max Discharge")

    axes[1].set_ylabel("Power (MW)")
    axes[1].set_title("Charge/Discharge Power")
    axes[1].legend()

    # Plot 3: State of Charge
    axes[2].plot(time_index, ops_filtered["soc_mwh"], color="green", linewidth=2, label="SOC")

    # Add SOC limits if we can infer them
    min_soc = ops_filtered["soc_mwh"].min()
    max_soc = ops_filtered["soc_mwh"].max()
    axes[2].axhline(y=max_soc, color="green", linestyle="--", alpha=0.5, label="Max SOC")
    axes[2].axhline(y=min_soc, color="green", linestyle="--", alpha=0.5, label="Min SOC")
    axes[2].fill_between(time_index, min_soc, max_soc, alpha=0.1, color="green", label="SOC Range")

    axes[2].set_ylabel("Energy (MWh)")
    axes[2].set_xlabel("Time")
    axes[2].set_title("State of Charge")
    axes[2].legend()

    # Format x-axis
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))

    plt.xticks(rotation=45)
    plt.tight_layout()

    logger.info(f"Generated battery operations plot for {battery_name}")
    return fig, axes


def plot_economic_analysis_from_csv(
    economic_df: pd.DataFrame,
    operations_df: pd.DataFrame,
    price_df: pd.DataFrame,
    scenario: int = 0,
    battery_id: int = 0,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot economic analysis from CSV data.

    Args:
        economic_df: Economic results DataFrame from CSV
        operations_df: Battery operations DataFrame from CSV
        price_df: Price data DataFrame from CSV
        scenario: Scenario index to plot
        battery_id: Battery ID to plot

    Returns:
        tuple: (figure, axes) objects
    """
    setup_plot_style()

    # Filter data
    econ_filtered = (
        economic_df[(economic_df["scenario"] == scenario) & (economic_df["battery_id"] == battery_id)]
        .copy()
        .sort_values("timestep")
    )

    ops_filtered = (
        operations_df[(operations_df["scenario"] == scenario) & (operations_df["battery_id"] == battery_id)]
        .copy()
        .sort_values("timestep")
    )

    if econ_filtered.empty:
        raise ValueError(f"No economic data found for scenario {scenario}, battery {battery_id}")

    # Create time index
    base_time = datetime(2024, 1, 1)
    time_index = [base_time + timedelta(hours=int(h)) for h in econ_filtered["timestep"]]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    battery_name = (
        econ_filtered["battery_name"].iloc[0] if "battery_name" in econ_filtered.columns else f"Battery_{battery_id}"
    )
    fig.suptitle(f"Economic Analysis - {battery_name} (Scenario {scenario})", fontsize=14)

    # Plot 1: Price and Operations
    axes[0].plot(time_index, econ_filtered["price_eur_mwh"], color="black", linewidth=1, label="Price")

    # Get indices where charging/discharging occurs
    charge_indices = ops_filtered["is_charging"] == 1
    discharge_indices = ops_filtered["is_discharging"] == 1

    # Plot charging points
    charge_times = [time_index[i] for i in range(len(charge_indices)) if charge_indices.iloc[i] == 1]
    charge_prices = [
        econ_filtered["price_eur_mwh"].iloc[i] for i in range(len(charge_indices)) if charge_indices.iloc[i] == 1
    ]
    if charge_times:
        axes[0].scatter(charge_times, charge_prices, color="blue", alpha=0.6, s=30, label="Charging")

    # Plot discharging points
    discharge_times = [time_index[i] for i in range(len(discharge_indices)) if discharge_indices.iloc[i] == 1]
    discharge_prices = [
        econ_filtered["price_eur_mwh"].iloc[i] for i in range(len(discharge_indices)) if discharge_indices.iloc[i] == 1
    ]
    if discharge_times:
        axes[0].scatter(discharge_times, discharge_prices, color="red", alpha=0.6, s=30, label="Discharging")
    axes[0].set_ylabel("Price (€/MWh)")
    axes[0].set_title("Price and Battery Actions")
    axes[0].legend()

    # Plot 2: Cumulative Revenue
    cumulative_profit = econ_filtered["net_profit_eur"].cumsum()
    cumulative_revenue = econ_filtered["net_revenue_eur"].cumsum()
    cumulative_degradation = econ_filtered["degradation_cost_eur"].cumsum()

    axes[1].plot(time_index, cumulative_profit, color="green", linewidth=2, label="Net Profit")
    axes[1].plot(time_index, cumulative_revenue, color="blue", linewidth=1, alpha=0.7, label="Gross Revenue")
    axes[1].plot(time_index, -cumulative_degradation, color="red", linewidth=1, alpha=0.7, label="Degradation Cost")
    axes[1].set_ylabel("Cumulative Revenue (€)")
    axes[1].set_title("Cumulative Financial Performance")
    axes[1].legend()

    # Plot 3: Hourly Profit/Loss
    profit_colors = ["green" if p > 0 else "red" for p in econ_filtered["net_profit_eur"]]
    axes[2].bar(
        time_index, econ_filtered["net_profit_eur"], width=timedelta(minutes=45), color=profit_colors, alpha=0.7
    )
    axes[2].axhline(y=0, color="black", linestyle="-", alpha=0.3)
    axes[2].set_ylabel("Hourly Profit (€)")
    axes[2].set_xlabel("Time")
    axes[2].set_title("Hourly Profit/Loss")

    # Format x-axis
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))

    plt.xticks(rotation=45)
    plt.tight_layout()

    # Print economic summary
    total_profit = econ_filtered["net_profit_eur"].sum()
    total_revenue = econ_filtered["net_revenue_eur"].sum()
    total_degradation = econ_filtered["degradation_cost_eur"].sum()
    charge_mask = ops_filtered["is_charging"] == 1
    discharge_mask = ops_filtered["is_discharging"] == 1

    avg_charge_price = econ_filtered[charge_mask]["price_eur_mwh"].mean() if charge_mask.any() else 0
    avg_discharge_price = econ_filtered[discharge_mask]["price_eur_mwh"].mean() if discharge_mask.any() else 0

    logger.info(f"Economic Analysis Summary for {battery_name}:")
    logger.info(f"  • Average charging price: €{avg_charge_price:.2f}/MWh")
    logger.info(f"  • Average discharging price: €{avg_discharge_price:.2f}/MWh")
    logger.info(f"  • Average spread captured: €{avg_discharge_price - avg_charge_price:.2f}/MWh")
    logger.info(f"  • Total gross revenue: €{total_revenue:.2f}")
    logger.info(f"  • Total degradation cost: €{-total_degradation:.2f}")
    logger.info(f"  • Total net profit: €{total_profit:.2f}")

    return fig, axes


def plot_performance_summary_from_csv(
    performance_df: pd.DataFrame, scenario: int = 0, battery_id: int = 0
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot performance summary from CSV data.

    Args:
        performance_df: Performance metrics DataFrame from CSV
        scenario: Scenario index to plot
        battery_id: Battery ID to plot

    Returns:
        tuple: (figure, axes) objects
    """
    setup_plot_style()

    # Filter data
    perf_filtered = performance_df[
        (performance_df["scenario"] == scenario) & (performance_df["battery_id"] == battery_id)
    ]

    if perf_filtered.empty:
        raise ValueError(f"No performance data found for scenario {scenario}, battery {battery_id}")

    perf_row = perf_filtered.iloc[0]
    battery_name = perf_row.get("battery_name", f"Battery_{battery_id}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Performance Summary - {battery_name} (Scenario {scenario})", fontsize=14)

    # Plot 1: Energy Metrics
    energy_metrics = ["total_charge_mwh", "total_discharge_mwh"]
    energy_values = [perf_row[metric] for metric in energy_metrics]
    energy_labels = ["Total Charged", "Total Discharged"]

    bars1 = axes[0, 0].bar(energy_labels, energy_values, color=["blue", "red"], alpha=0.7)
    axes[0, 0].set_ylabel("Energy (MWh)")
    axes[0, 0].set_title("Energy Throughput")

    # Add values on bars
    for bar, value in zip(bars1, energy_values, strict=False):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(energy_values) * 0.01,
            f"{value:.1f} MWh",
            ha="center",
            va="bottom",
        )

    # Plot 2: Efficiency Metrics
    eff_actual = perf_row["round_trip_efficiency"] * 100
    eff_theoretical = perf_row["theoretical_efficiency"] * 100

    bars2 = axes[0, 1].bar(
        ["Actual RT Efficiency", "Theoretical RT Efficiency"],
        [eff_actual, eff_theoretical],
        color=["green", "lightgreen"],
        alpha=0.7,
    )
    axes[0, 1].set_ylabel("Efficiency (%)")
    axes[0, 1].set_title("Round-trip Efficiency")
    axes[0, 1].set_ylim(0, max(100, max(eff_actual, eff_theoretical) * 1.1))

    for bar, value in zip(bars2, [eff_actual, eff_theoretical], strict=False):
        axes[0, 1].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value:.1f}%", ha="center", va="bottom"
        )

    # Plot 3: Utilization Metrics
    utilization_metrics = ["soc_utilization_pct", "power_utilization_charge_pct", "power_utilization_discharge_pct"]
    utilization_values = [perf_row[metric] for metric in utilization_metrics]
    utilization_labels = ["SOC Utilization", "Charge Power", "Discharge Power"]

    bars3 = axes[1, 0].bar(utilization_labels, utilization_values, color=["orange", "blue", "red"], alpha=0.7)
    axes[1, 0].set_ylabel("Utilization (%)")
    axes[1, 0].set_title("Resource Utilization")
    axes[1, 0].set_ylim(0, 110)

    for bar, value in zip(bars3, utilization_values, strict=False):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value:.1f}%", ha="center", va="bottom"
        )

    # Plot 4: Cycle Information
    cycles = perf_row["equivalent_cycles"]
    avg_soc = perf_row["avg_soc_mwh"]

    cycle_data = {"Equivalent\nFull Cycles": cycles, "Average SOC\n(MWh)": avg_soc}

    bars4 = axes[1, 1].bar(cycle_data.keys(), cycle_data.values(), color=["purple", "brown"], alpha=0.7)
    axes[1, 1].set_title("Cycling and SOC Metrics")

    # Dual y-axis for different units
    ax_twin = axes[1, 1].twinx()

    # Add values on bars with appropriate positioning
    for i, (bar, (label, value)) in enumerate(zip(bars4, cycle_data.items(), strict=False)):
        if i == 0:  # Cycles
            axes[1, 1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + cycles * 0.05,
                f"{value:.2f}",
                ha="center",
                va="bottom",
            )
            axes[1, 1].set_ylabel("Cycles", color="purple")
        else:  # SOC
            axes[1, 1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + avg_soc * 0.05,
                f"{value:.1f} MWh",
                ha="center",
                va="bottom",
            )

    plt.tight_layout()

    # Log performance summary
    logger.info(f"Performance Analysis Summary for {battery_name}:")
    logger.info(f"  • Round-trip efficiency: {eff_actual:.1f}% (vs {eff_theoretical:.1f}% theoretical)")
    logger.info(f"  • Equivalent full cycles: {cycles:.2f}")
    logger.info(f"  • Average SOC utilization: {perf_row['soc_utilization_pct']:.1f}%")
    logger.info(
        f"  • Peak power utilization: {max(perf_row['power_utilization_charge_pct'], perf_row['power_utilization_discharge_pct']):.1f}%"
    )
    logger.info(f"  • Total energy charged: {perf_row['total_charge_mwh']:.1f} MWh")
    logger.info(f"  • Total energy discharged: {perf_row['total_discharge_mwh']:.1f} MWh")

    return fig, axes
