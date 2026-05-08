"""
Comprehensive visualization and analysis tools for battery optimization results.

This module provides advanced plotting capabilities to understand and debug
battery optimization behavior, including economic analysis, performance metrics,
and optimizer comparisons.
"""

from datetime import timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from energy_trading.types import BatterySpec, OptimizationInput
from energy_trading.optimization.battery_optimizer import OptimizationResult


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


def plot_battery_operation(
    vec_result: OptimizationResult,
    forecast: OptimizationInput,
    battery: BatterySpec,
    scenario: int = 0,
    battery_idx: int = 0,
    days_to_show: int | None = None,
):
    """
    Plot comprehensive battery operation analysis.

    Shows SOC, charge/discharge power, and prices over time in subplots.
    """
    setup_plot_style()

    # Extract data
    soc_values = vec_result.soc[scenario, battery_idx, :]
    charge_values = vec_result.charge[scenario, battery_idx, :]
    discharge_values = vec_result.discharge[scenario, battery_idx, :]
    prices = forecast.trajectories[scenario].prices

    # Create time index
    ds = forecast.trajectories[scenario].ds
    if ds is not None and len(ds) > 0:
        time_index = pd.to_datetime(ds)
    else:
        time_index = pd.date_range("2024-01-01", periods=len(prices), freq="h")

    # Limit to specified days if requested
    if days_to_show:
        end_idx = min(days_to_show * 24, len(time_index))
        time_index = time_index[:end_idx]
        soc_values = soc_values[:end_idx]
        charge_values = charge_values[:end_idx]
        discharge_values = discharge_values[:end_idx]
        prices = prices[:end_idx]

    # Create subplots
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)

    # Plot 1: Prices
    axes[0].plot(time_index, prices, color="black", linewidth=1, label="Price")
    axes[0].set_ylabel("Price (€/MWh)")
    axes[0].set_title(f"{battery.name} - Market Prices and Battery Operation")
    axes[0].legend()

    # Highlight charge/discharge periods with background colors
    charge_mask = charge_values > 0.1
    discharge_mask = discharge_values > 0.1

    if charge_mask.any():
        axes[0].fill_between(
            time_index,
            axes[0].get_ylim()[0],
            axes[0].get_ylim()[1],
            where=charge_mask,
            alpha=0.2,
            color="blue",
            label="Charging periods",
        )
    if discharge_mask.any():
        axes[0].fill_between(
            time_index,
            axes[0].get_ylim()[0],
            axes[0].get_ylim()[1],
            where=discharge_mask,
            alpha=0.2,
            color="red",
            label="Discharging periods",
        )

    # Plot 2: Charge/Discharge Power
    axes[1].bar(time_index, charge_values, width=timedelta(minutes=45), color="blue", alpha=0.7, label="Charge Power")
    axes[1].bar(
        time_index, -discharge_values, width=timedelta(minutes=45), color="red", alpha=0.7, label="Discharge Power"
    )
    axes[1].axhline(y=battery.max_charge_power_mw, color="blue", linestyle="--", alpha=0.5, label="Max Charge")
    axes[1].axhline(y=-battery.max_discharge_power_mw, color="red", linestyle="--", alpha=0.5, label="Max Discharge")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_title("Charge/Discharge Power")
    axes[1].legend()

    # Plot 3: State of Charge
    axes[2].plot(time_index, soc_values, color="green", linewidth=2, label="SOC")
    axes[2].axhline(y=battery.max_soc_mwh, color="green", linestyle="--", alpha=0.5, label="Max SOC")
    axes[2].axhline(y=battery.min_soc_mwh, color="green", linestyle="--", alpha=0.5, label="Min SOC")
    axes[2].axhline(y=battery.initial_soc_mwh, color="gray", linestyle=":", alpha=0.7, label="Initial SOC")
    axes[2].fill_between(
        time_index, battery.min_soc_mwh, battery.max_soc_mwh, alpha=0.1, color="green", label="SOC Range"
    )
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

    return fig, axes


def plot_economic_analysis(
    vec_result: OptimizationResult,
    forecast: OptimizationInput,
    battery: BatterySpec,
    scenario: int = 0,
    battery_idx: int = 0,
):
    """
    Plot economic analysis showing arbitrage behavior and profitability.
    """
    setup_plot_style()

    # Extract data
    charge_values = vec_result.charge[scenario, battery_idx, :]
    discharge_values = vec_result.discharge[scenario, battery_idx, :]
    prices = forecast.trajectories[min(scenario, forecast.n_scenarios - 1)].prices

    # Calculate economic metrics
    charging_prices = prices[charge_values > 0.1]
    discharging_prices = prices[discharge_values > 0.1]

    # Revenue calculation per hour
    hourly_revenue = discharge_values * prices - charge_values * prices
    cumulative_revenue = np.cumsum(hourly_revenue)

    # Degradation costs per hour
    hourly_degradation = np.zeros_like(hourly_revenue)
    if battery.degradation_cost_per_mwh:
        hourly_degradation = -(charge_values + discharge_values) * battery.degradation_cost_per_mwh

    net_hourly_profit = hourly_revenue + hourly_degradation
    cumulative_profit = np.cumsum(net_hourly_profit)

    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{battery.name} - Economic Analysis", fontsize=14)

    # Plot 1: Price vs Actions scatter
    axes[0, 0].scatter(charging_prices, [1] * len(charging_prices), color="blue", alpha=0.6, s=30, label="Charging")
    axes[0, 0].scatter(
        discharging_prices, [0] * len(discharging_prices), color="red", alpha=0.6, s=30, label="Discharging"
    )
    axes[0, 0].axvline(x=np.median(prices), color="black", linestyle="--", alpha=0.5, label="Median Price")
    axes[0, 0].set_xlabel("Price (€/MWh)")
    axes[0, 0].set_ylabel("Action (0=Discharge, 1=Charge)")
    axes[0, 0].set_title("Arbitrage Behavior: Price vs. Action")
    axes[0, 0].legend()
    axes[0, 0].set_yticks([0, 1])
    axes[0, 0].set_yticklabels(["Discharge", "Charge"])

    # Plot 2: Price distribution for charging vs discharging
    axes[0, 1].hist(charging_prices, bins=20, alpha=0.6, color="blue", label="Charging", density=True)
    axes[0, 1].hist(discharging_prices, bins=20, alpha=0.6, color="red", label="Discharging", density=True)
    axes[0, 1].axvline(
        x=np.mean(charging_prices) if len(charging_prices) > 0 else 0,
        color="blue",
        linestyle="--",
        label=f"Avg Charge Price: €{np.mean(charging_prices):.2f}",
    )
    axes[0, 1].axvline(
        x=np.mean(discharging_prices) if len(discharging_prices) > 0 else 0,
        color="red",
        linestyle="--",
        label=f"Avg Discharge Price: €{np.mean(discharging_prices):.2f}",
    )
    axes[0, 1].set_xlabel("Price (€/MWh)")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("Price Distribution by Action")
    axes[0, 1].legend()

    # Plot 3: Hourly profit breakdown
    time_hours = np.arange(len(hourly_revenue))
    axes[1, 0].bar(time_hours, hourly_revenue, alpha=0.7, color="green", label="Gross Revenue")
    axes[1, 0].bar(time_hours, hourly_degradation, alpha=0.7, color="orange", label="Degradation Cost")
    axes[1, 0].plot(time_hours, net_hourly_profit, color="black", linewidth=1, label="Net Profit")
    axes[1, 0].axhline(y=0, color="black", linestyle="-", alpha=0.3)
    axes[1, 0].set_xlabel("Hour")
    axes[1, 0].set_ylabel("Profit (€)")
    axes[1, 0].set_title("Hourly Profit Breakdown")
    axes[1, 0].legend()

    # Plot 4: Cumulative profit
    axes[1, 1].plot(time_hours, cumulative_revenue, color="green", linewidth=2, label="Cumulative Revenue")
    axes[1, 1].plot(
        time_hours, np.cumsum(hourly_degradation), color="orange", linewidth=2, label="Cumulative Degradation Cost"
    )
    axes[1, 1].plot(time_hours, cumulative_profit, color="black", linewidth=2, label="Cumulative Net Profit")
    axes[1, 1].axhline(y=0, color="black", linestyle="-", alpha=0.3)
    axes[1, 1].set_xlabel("Hour")
    axes[1, 1].set_ylabel("Cumulative Profit (€)")
    axes[1, 1].set_title(f"Cumulative Profit: €{cumulative_profit[-1]:.2f}")
    axes[1, 1].legend()

    plt.tight_layout()

    # Print economic summary
    avg_spread = (
        np.mean(discharging_prices) - np.mean(charging_prices)
        if len(charging_prices) > 0 and len(discharging_prices) > 0
        else 0
    )
    print("\n💰 Economic Analysis Summary:")
    print(f"   • Average charging price: €{np.mean(charging_prices):.2f}/MWh")
    print(f"   • Average discharging price: €{np.mean(discharging_prices):.2f}/MWh")
    print(f"   • Average spread captured: €{avg_spread:.2f}/MWh")
    print(f"   • Total gross revenue: €{cumulative_revenue[-1]:.2f}")
    print(f"   • Total degradation cost: €{np.sum(hourly_degradation):.2f}")
    print(f"   • Total net profit: €{cumulative_profit[-1]:.2f}")

    return fig, axes


def plot_efficiency_analysis(
    vec_result: OptimizationResult,
    forecast: OptimizationInput,
    battery: BatterySpec,
    scenario: int = 0,
    battery_idx: int = 0,
):
    """
    Plot efficiency and utilization analysis.
    """
    setup_plot_style()

    # Extract data
    soc_values = vec_result.soc[scenario, battery_idx, :]
    charge_values = vec_result.charge[scenario, battery_idx, :]
    discharge_values = vec_result.discharge[scenario, battery_idx, :]

    # Calculate metrics
    total_charge = np.sum(charge_values)
    total_discharge = np.sum(discharge_values)
    round_trip_efficiency = total_discharge / total_charge if total_charge > 0 else 0

    # SOC utilization over time
    soc_utilization = (soc_values - battery.min_soc_mwh) / (battery.max_soc_mwh - battery.min_soc_mwh)

    # Power utilization
    charge_utilization = charge_values / battery.max_charge_power_mw
    discharge_utilization = discharge_values / battery.max_discharge_power_mw

    # Cycle depth analysis (approximate)
    soc_changes = np.abs(np.diff(soc_values))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{battery.name} - Efficiency and Utilization Analysis", fontsize=14)

    # Plot 1: SOC utilization over time
    time_hours = np.arange(len(soc_utilization))
    axes[0, 0].plot(time_hours, soc_utilization * 100, color="green", linewidth=2)
    axes[0, 0].axhline(y=50, color="gray", linestyle="--", alpha=0.5, label="50% Utilization")
    axes[0, 0].fill_between(time_hours, 0, soc_utilization * 100, alpha=0.3, color="green")
    axes[0, 0].set_xlabel("Hour")
    axes[0, 0].set_ylabel("SOC Utilization (%)")
    axes[0, 0].set_title(f"SOC Utilization (Avg: {np.mean(soc_utilization) * 100:.1f}%)")
    axes[0, 0].set_ylim(0, 100)

    # Plot 2: Power utilization
    axes[0, 1].plot(time_hours, charge_utilization * 100, color="blue", alpha=0.7, label="Charge Utilization")
    axes[0, 1].plot(time_hours, discharge_utilization * 100, color="red", alpha=0.7, label="Discharge Utilization")
    axes[0, 1].axhline(y=100, color="black", linestyle="--", alpha=0.5, label="100% Power")
    axes[0, 1].set_xlabel("Hour")
    axes[0, 1].set_ylabel("Power Utilization (%)")
    axes[0, 1].set_title("Power Utilization Over Time")
    axes[0, 1].legend()
    axes[0, 1].set_ylim(0, 110)

    # Plot 3: Efficiency metrics
    efficiency_data = [
        round_trip_efficiency * 100,
        battery.eff_charge * 100,
        battery.eff_discharge * 100,
        battery.eff_charge * battery.eff_discharge * 100,
    ]
    efficiency_labels = ["Realized RT Eff", "Charge Eff", "Discharge Eff", "Theoretical RT Eff"]
    colors = ["orange", "blue", "red", "gray"]

    bars = axes[1, 0].bar(efficiency_labels, efficiency_data, color=colors, alpha=0.7)
    axes[1, 0].set_ylabel("Efficiency (%)")
    axes[1, 0].set_title("Efficiency Comparison")
    axes[1, 0].set_ylim(0, 100)

    # Add value labels on bars
    for bar, value in zip(bars, efficiency_data, strict=False):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value:.1f}%", ha="center", va="bottom"
        )

    # Plot 4: Cycle depth distribution
    axes[1, 1].hist(soc_changes[soc_changes > 0.1], bins=20, alpha=0.7, color="purple", density=True)
    axes[1, 1].axvline(
        x=np.mean(soc_changes[soc_changes > 0.1]),
        color="black",
        linestyle="--",
        label=f"Mean: {np.mean(soc_changes[soc_changes > 0.1]):.1f} MWh",
    )
    axes[1, 1].set_xlabel("SOC Change (MWh)")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].set_title("Cycle Depth Distribution")
    axes[1, 1].legend()

    plt.tight_layout()

    # Print efficiency summary
    equivalent_cycles = total_discharge / battery.capacity_mwh if battery.capacity_mwh > 0 else 0
    avg_soc_util = np.mean(soc_utilization) * 100
    max_power_util = max(np.max(charge_utilization), np.max(discharge_utilization)) * 100

    print("\n⚡ Efficiency Analysis Summary:")
    print(
        f"   • Round-trip efficiency: {round_trip_efficiency * 100:.1f}% (vs {battery.eff_charge * battery.eff_discharge * 100:.1f}% theoretical)"
    )
    print(f"   • Equivalent full cycles: {equivalent_cycles:.2f}")
    print(f"   • Average SOC utilization: {avg_soc_util:.1f}%")
    print(f"   • Peak power utilization: {max_power_util:.1f}%")
    print(f"   • Total energy charged: {total_charge:.1f} MWh")
    print(f"   • Total energy discharged: {total_discharge:.1f} MWh")

    return fig, axes


def plot_optimizer_comparison(
    orig_result: dict,
    vec_result: OptimizationResult,
    forecast: OptimizationInput,
    battery: BatterySpec,
    scenario: int = 0,
    battery_idx: int = 0,
):
    """
    Compare results between original and vectorized optimizers.
    """
    setup_plot_style()

    # Extract vectorized data
    vec_soc = vec_result.soc[scenario, battery_idx, :]
    vec_charge = vec_result.charge[scenario, battery_idx, :]
    vec_discharge = vec_result.discharge[scenario, battery_idx, :]

    # Extract original data (dict format)
    hours = len(vec_soc)
    orig_soc = [orig_result["soc"].get((scenario, battery_idx, h), 0) for h in range(hours)]
    orig_charge = [orig_result["charge"].get((scenario, battery_idx, h), 0) for h in range(hours)]
    orig_discharge = [orig_result["discharge"].get((scenario, battery_idx, h), 0) for h in range(hours)]

    time_hours = np.arange(hours)

    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    fig.suptitle("Optimizer Comparison: Original vs Vectorized", fontsize=14)

    # SOC comparison
    axes[0].plot(time_hours, orig_soc, "b--", linewidth=2, label="Original", alpha=0.7)
    axes[0].plot(time_hours, vec_soc, "r-", linewidth=2, label="Vectorized", alpha=0.7)
    axes[0].set_ylabel("SOC (MWh)")
    axes[0].set_title("State of Charge Comparison")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Charge comparison
    axes[1].plot(time_hours, orig_charge, "b--", linewidth=2, label="Original", alpha=0.7)
    axes[1].plot(time_hours, vec_charge, "r-", linewidth=2, label="Vectorized", alpha=0.7)
    axes[1].set_ylabel("Charge Power (MW)")
    axes[1].set_title("Charge Power Comparison")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Discharge comparison
    axes[2].plot(time_hours, orig_discharge, "b--", linewidth=2, label="Original", alpha=0.7)
    axes[2].plot(time_hours, vec_discharge, "r-", linewidth=2, label="Vectorized", alpha=0.7)
    axes[2].set_ylabel("Discharge Power (MW)")
    axes[2].set_xlabel("Hour")
    axes[2].set_title("Discharge Power Comparison")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    # Calculate differences
    soc_diff = np.abs(np.array(orig_soc) - vec_soc)
    charge_diff = np.abs(np.array(orig_charge) - vec_charge)
    discharge_diff = np.abs(np.array(orig_discharge) - vec_discharge)

    print("\n🔍 Optimizer Comparison Summary:")
    print(f"   • Max SOC difference: {np.max(soc_diff):.6f} MWh")
    print(f"   • Max charge difference: {np.max(charge_diff):.6f} MW")
    print(f"   • Max discharge difference: {np.max(discharge_diff):.6f} MW")
    print(f"   • SOC RMSE: {np.sqrt(np.mean(soc_diff**2)):.8f} MWh")
    print(
        f"   • Optimizers are {'✅ equivalent' if np.max([np.max(soc_diff), np.max(charge_diff), np.max(discharge_diff)]) < 1e-6 else '❌ different'}"
    )

    return fig, axes


def create_summary_dashboard(pipeline_results: dict):
    """
    Create a comprehensive dashboard summarizing all optimization results.
    """
    setup_plot_style()

    vec_result = pipeline_results["results"]["vectorized"]["result"]
    forecast = pipeline_results["price_forecasts"][0]
    battery = pipeline_results["battery_specs"][0]
    analysis = pipeline_results["analysis"]

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle("Battery Optimization Dashboard", fontsize=16)

    # Create a complex subplot layout
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

    scenario, battery_idx = 0, 0
    soc_values = vec_result.soc[scenario, battery_idx, :]
    charge_values = vec_result.charge[scenario, battery_idx, :]
    discharge_values = vec_result.discharge[scenario, battery_idx, :]
    prices = forecast.trajectories[min(scenario, forecast.n_scenarios - 1)].prices
    time_hours = np.arange(len(soc_values))

    # Top row: Key time series
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(time_hours, prices, "k-", alpha=0.7, label="Price")
    ax1.set_ylabel("Price (€/MWh)", color="k")
    ax1_twin = ax1.twinx()
    ax1_twin.plot(time_hours, soc_values, "g-", linewidth=2, label="SOC")
    ax1_twin.set_ylabel("SOC (MWh)", color="g")
    ax1.set_title("Price and SOC Over Time")
    ax1.legend(loc="upper left")
    ax1_twin.legend(loc="upper right")

    ax2 = fig.add_subplot(gs[0, 2:])
    ax2.bar(time_hours, charge_values, alpha=0.7, color="blue", label="Charge")
    ax2.bar(time_hours, -discharge_values, alpha=0.7, color="red", label="Discharge")
    ax2.set_ylabel("Power (MW)")
    ax2.set_title("Charge/Discharge Power")
    ax2.legend()

    # Middle row: Economic analysis
    ax3 = fig.add_subplot(gs[1, 0])
    financial = analysis["financial"]
    categories = ["Gross\nRevenue", "Degradation\nCost", "Net\nRevenue"]
    values = [financial["gross_revenue_eur"], -financial["degradation_cost_eur"], financial["net_revenue_eur"]]
    colors = ["green", "red", "blue"]
    bars = ax3.bar(categories, values, color=colors, alpha=0.7)
    ax3.set_ylabel("Revenue (€)")
    ax3.set_title("Financial Breakdown")
    ax3.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    for bar, value in zip(bars, values, strict=False):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (5 if value >= 0 else -15),
            f"€{value:.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
        )

    ax4 = fig.add_subplot(gs[1, 1])
    utilization = analysis["utilization"]
    util_categories = ["SOC\nUtilization", "Power\nUtilization"]
    util_values = [utilization["soc_utilization_pct"], utilization["power_utilization_pct"]]
    ax4.bar(util_categories, util_values, color=["green", "orange"], alpha=0.7)
    ax4.set_ylabel("Utilization (%)")
    ax4.set_title("Asset Utilization")
    ax4.set_ylim(0, 100)
    for i, value in enumerate(util_values):
        ax4.text(i, value + 2, f"{value:.1f}%", ha="center", va="bottom")

    # Performance metrics
    ax5 = fig.add_subplot(gs[1, 2])
    energy = analysis["energy"]
    ax5.pie(
        [energy["total_charge_mwh"], energy["total_discharge_mwh"]],
        labels=["Charged", "Discharged"],
        colors=["lightblue", "lightcoral"],
        autopct="%1.1f MWh",
        startangle=90,
    )
    ax5.set_title(f"Energy Flow\n(RT Eff: {energy['round_trip_efficiency'] * 100:.1f}%)")

    # Arbitrage effectiveness
    ax6 = fig.add_subplot(gs[1, 3])
    charge_mask = charge_values > 0.1
    discharge_mask = discharge_values > 0.1
    if charge_mask.any() and discharge_mask.any():
        charging_prices = prices[charge_mask]
        discharging_prices = prices[discharge_mask]
        ax6.hist(charging_prices, bins=15, alpha=0.6, color="blue", label="Charging", density=True)
        ax6.hist(discharging_prices, bins=15, alpha=0.6, color="red", label="Discharging", density=True)
        ax6.axvline(np.mean(charging_prices), color="blue", linestyle="--")
        ax6.axvline(np.mean(discharging_prices), color="red", linestyle="--")
        ax6.set_xlabel("Price (€/MWh)")
        ax6.set_title("Arbitrage Effectiveness")
        ax6.legend()

    # Bottom row: Summary statistics
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis("off")

    # Create summary text
    setup_info = pipeline_results["setup_info"]
    summary_text = f"""
    OPTIMIZATION SUMMARY

    Battery Configuration: {battery.name}
    Capacity: {battery.capacity_mwh} MWh | Power: {battery.max_charge_power_mw}/{battery.max_discharge_power_mw} MW
    Horizon: {setup_info["horizon_days"]} days | Price Range: €{setup_info["price_stats"]["min_price"]:.1f}-€{setup_info["price_stats"]["max_price"]:.1f}/MWh

    PERFORMANCE METRICS
    Net Revenue: €{financial["net_revenue_eur"]:.2f} | Revenue per MWh: €{financial["revenue_per_mwh"]:.2f}
    Round-trip Efficiency: {energy["round_trip_efficiency"] * 100:.1f}% | Equivalent Cycles: {energy["equivalent_cycles"]:.2f}
    Solve Time: {analysis["performance"]["solve_time"]:.3f}s | Objective Value: €{analysis["performance"]["objective_value"]:.2f}
    """

    ax7.text(
        0.05,
        0.95,
        summary_text,
        transform=ax7.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
    )

    return fig
