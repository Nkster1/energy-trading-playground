"""
Common plotting utilities and abstractions for battery optimization visualization.

This module provides reusable components to avoid code duplication across
different plotting functions.
"""

import logging
from datetime import datetime, timedelta
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PlotConfig:
    """Configuration class for consistent plot styling."""

    def __init__(self, figsize=(12, 8), style="default"):
        self.figsize = figsize
        self.style = style
        self.rcParams = {
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.3,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
        }

    def apply(self):
        """Apply plot styling configuration."""
        plt.style.use(self.style)
        plt.rcParams.update({**self.rcParams, "figure.figsize": self.figsize})


class DataFilter:
    """Utility class for consistent data filtering operations."""

    @staticmethod
    def filter_scenario_battery(df: pd.DataFrame, scenario: int, battery_id: int | None = None) -> pd.DataFrame:
        """Filter DataFrame by scenario and optionally battery_id."""
        filtered = df[df["scenario"] == scenario].copy()

        if battery_id is not None:
            filtered = filtered[filtered["battery_id"] == battery_id]

        if filtered.empty:
            raise ValueError(
                f"No data found for scenario {scenario}" + (f", battery {battery_id}" if battery_id is not None else "")
            )

        # Only sort by timestep if the column exists
        if "timestep" in filtered.columns:
            return filtered.sort_values("timestep")
        return filtered

    @staticmethod
    def limit_timesteps(df: pd.DataFrame, days_to_show: int | None = None) -> pd.DataFrame:
        """Limit data to specified number of days."""
        if days_to_show is not None:
            max_timestep = days_to_show * 24 - 1
            df = df[df["timestep"] <= max_timestep]
        return df

    @staticmethod
    def create_time_index(timesteps: pd.Series, base_date: datetime = None) -> list[datetime]:
        """Create datetime index from timestep series."""
        if base_date is None:
            base_date = datetime(2024, 1, 1)
        return [base_date + timedelta(hours=int(h)) for h in timesteps]


class PlotAggregator:
    """Utility class for common data aggregation operations."""

    @staticmethod
    def aggregate_portfolio_operations(operations_df: pd.DataFrame, scenario: int) -> pd.DataFrame:
        """Aggregate battery operations to portfolio level."""
        ops_scenario = DataFilter.filter_scenario_battery(operations_df, scenario)

        return (
            ops_scenario.groupby("timestep")
            .agg({
                "soc_mwh": "sum",
                "charge_mw": "sum",
                "discharge_mw": "sum",
                "is_charging": "sum",
                "is_discharging": "sum",
            })
            .reset_index()
        )

    @staticmethod
    def aggregate_portfolio_economics(economic_df: pd.DataFrame, scenario: int) -> pd.DataFrame:
        """Aggregate economic results to portfolio level."""
        econ_scenario = DataFilter.filter_scenario_battery(economic_df, scenario)

        return (
            econ_scenario.groupby("timestep")
            .agg({
                "net_profit_eur": "sum",
                "net_revenue_eur": "sum",
                "degradation_cost_eur": "sum",
                "charge_cost_eur": "sum",
                "discharge_revenue_eur": "sum",
            })
            .reset_index()
        )

    @staticmethod
    def get_battery_summary_stats(performance_df: pd.DataFrame, scenario: int) -> dict[str, Any]:
        """Get summary statistics for battery fleet."""
        # Performance metrics don't have timestep, just filter by scenario
        perf_scenario = performance_df[performance_df["scenario"] == scenario].copy()

        if perf_scenario.empty:
            raise ValueError(f"No performance data found for scenario {scenario}")

        return {
            "n_batteries": len(perf_scenario),
            "avg_efficiency": perf_scenario["round_trip_efficiency"].mean(),
            "avg_utilization": perf_scenario["soc_utilization_pct"].mean(),
            "total_cycles": perf_scenario["equivalent_cycles"].sum(),
            "efficiency_std": perf_scenario["round_trip_efficiency"].std(),
            "utilization_std": perf_scenario["soc_utilization_pct"].std(),
        }


class PlotFormatter:
    """Utility class for consistent plot formatting."""

    @staticmethod
    def format_time_axis(axes, time_index: list[datetime], interval_hours: int = 12):
        """Apply consistent time axis formatting."""
        if not isinstance(axes, (list, np.ndarray)):
            axes = [axes]

        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=interval_hours))

        plt.xticks(rotation=45)

    @staticmethod
    def add_power_bars(
        ax, time_index: list[datetime], charge_values: pd.Series, discharge_values: pd.Series, width_minutes: int = 45
    ):
        """Add standard charge/discharge power bars."""
        width = timedelta(minutes=width_minutes)

        ax.bar(time_index, charge_values, width=width, color="blue", alpha=0.7, label="Charge Power")
        ax.bar(time_index, -discharge_values, width=width, color="red", alpha=0.7, label="Discharge Power")

    @staticmethod
    def add_price_line(ax, time_index: list[datetime], prices: pd.Series, **kwargs):
        """Add standard price line to plot."""
        default_style = {"color": "black", "linewidth": 1, "label": "Price"}
        default_style.update(kwargs)
        ax.plot(time_index, prices, **default_style)

    @staticmethod
    def add_soc_plot(
        ax,
        time_index: list[datetime],
        soc_values: pd.Series,
        min_soc: float | None = None,
        max_soc: float | None = None,
    ):
        """Add standard SOC plot with optional limits."""
        ax.plot(time_index, soc_values, color="green", linewidth=2, label="SOC")

        if min_soc is not None:
            ax.axhline(y=min_soc, color="green", linestyle="--", alpha=0.5, label="Min SOC")
        if max_soc is not None:
            ax.axhline(y=max_soc, color="green", linestyle="--", alpha=0.5, label="Max SOC")

        if min_soc is not None and max_soc is not None:
            ax.fill_between(time_index, min_soc, max_soc, alpha=0.1, color="green", label="SOC Range")


class PlotLogger:
    """Utility class for consistent logging across plot functions."""

    @staticmethod
    def log_single_battery_summary(
        battery_name: str,
        scenario: int,
        operations_df: pd.DataFrame,
        economic_df: pd.DataFrame,
        performance_df: pd.DataFrame,
    ):
        """Log summary for single battery analysis."""
        ops_data = operations_df.iloc[0] if len(operations_df) > 0 else {}
        econ_sum = economic_df["net_profit_eur"].sum() if len(economic_df) > 0 else 0
        perf_data = performance_df.iloc[0] if len(performance_df) > 0 else {}

        logger.info(f"Battery Analysis Summary for {battery_name} (Scenario {scenario}):")
        logger.info(f"  • Total profit: €{econ_sum:.2f}")
        logger.info(f"  • Cycles: {perf_data.get('equivalent_cycles', 0):.2f}")
        logger.info(f"  • Efficiency: {perf_data.get('round_trip_efficiency', 0) * 100:.1f}%")

    @staticmethod
    def log_portfolio_summary(
        scenario: int, portfolio_stats: dict[str, Any], total_profit: float, total_capacity: float
    ):
        """Log summary for portfolio analysis."""
        logger.info(f"Portfolio Analysis Summary (Scenario {scenario}):")
        logger.info(f"  • Fleet size: {portfolio_stats['n_batteries']} batteries")
        logger.info(f"  • Total capacity: {total_capacity:.1f} MWh")
        logger.info(f"  • Total profit: €{total_profit:.2f}")
        logger.info(f"  • Average efficiency: {portfolio_stats['avg_efficiency'] * 100:.1f}%")
        logger.info(f"  • Average utilization: {portfolio_stats['avg_utilization']:.1f}%")


def create_standard_subplots(
    n_plots: int, figsize: tuple[int, int] = None, title: str = None, sharex: bool = True
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Create standard subplot arrangement with consistent styling."""
    config = PlotConfig(figsize=figsize or (14, 10))
    config.apply()

    fig, axes = plt.subplots(n_plots, 1, figsize=config.figsize, sharex=sharex)

    if not isinstance(axes, (list, np.ndarray)):
        axes = [axes]

    if title:
        fig.suptitle(title, fontsize=14)

    return fig, axes


def plot_basic_battery_operations(
    operations_df: pd.DataFrame,
    price_df: pd.DataFrame,
    scenario: int = 0,
    battery_id: int = 0,
    days_to_show: int | None = None,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Create basic battery operations plot using reusable components.

    This demonstrates how to build plots using the abstracted utilities.
    """
    # Filter and prepare data
    ops_filtered = DataFilter.filter_scenario_battery(operations_df, scenario, battery_id)
    ops_filtered = DataFilter.limit_timesteps(ops_filtered, days_to_show)

    time_index = DataFilter.create_time_index(ops_filtered["timestep"])
    price_values = price_df["price"].iloc[: len(ops_filtered)].values

    battery_name = (
        ops_filtered["battery_name"].iloc[0] if "battery_name" in ops_filtered.columns else f"Battery_{battery_id}"
    )

    # Create figure
    fig, axes = create_standard_subplots(3, title=f"Battery Operations - {battery_name} (Scenario {scenario})")

    # Plot 1: Price with activity indicators
    PlotFormatter.add_price_line(axes[0], time_index, price_values)
    # Add charging/discharging background colors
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

    axes[0].set_ylabel("Price (€/MWh)")
    axes[0].set_title("Electricity Prices with Battery Operations")
    axes[0].legend()

    # Plot 2: Power
    PlotFormatter.add_power_bars(axes[1], time_index, ops_filtered["charge_mw"], ops_filtered["discharge_mw"])
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_title("Charge/Discharge Power")
    axes[1].legend()

    # Plot 3: SOC
    PlotFormatter.add_soc_plot(axes[2], time_index, ops_filtered["soc_mwh"])
    axes[2].set_ylabel("Energy (MWh)")
    axes[2].set_xlabel("Time")
    axes[2].set_title("State of Charge")
    axes[2].legend()

    # Format all axes
    PlotFormatter.format_time_axis(axes, time_index)
    plt.tight_layout()

    # Log summary
    PlotLogger.log_single_battery_summary(battery_name, scenario, ops_filtered, pd.DataFrame(), pd.DataFrame())

    return fig, axes
