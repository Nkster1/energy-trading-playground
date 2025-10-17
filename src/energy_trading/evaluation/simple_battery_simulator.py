"""
SimpleBatterySimulator - Greedy PnL Evaluation Metric.

This module implements the PRIMARY METRIC for evaluating forecast quality:
economic profitability via simulated battery trading.

Key Design Principles:
- Greedy algorithm: charge in bottom 33% price hours, discharge in top 33%
- Uses forecasted prices for trading decisions
- Executes against actual prices for PnL calculation
- Simple, interpretable, economically meaningful

Usage:
    pnl_eur = simulated_trading_pnl(
        y_true=actual_prices,
        y_pred=forecasted_prices,
        battery_capacity_mwh=1.0,
        battery_power_mw=1.0
    )
"""

import numpy as np
import polars as pl


def simulated_trading_pnl(
    y_true: pl.Series | np.ndarray | list,
    y_pred: pl.Series | np.ndarray | list,
    battery_capacity_mwh: float = 2.0,
    battery_power_mw: float = 1.0,
    percentiles: float = 0.33,  # Renaming to be clearer about the fraction
    round_trip_efficiency: float = 0.90,  # New argument for fidelity
) -> float:
    """
    Calculate PnL from improved greedy battery trading strategy.

    Strategy:
    1. Identify bottom N% (CHARGE) and top N% (DISCHARGE) based on forecast.
    2. Prioritize trades: Cheapest CHARGE hours first, most expensive DISCHARGE hours first.
    3. Execute trades at ACTUAL prices, applying SOC limits and Round-Trip Efficiency (RTE).

    Args:
        y_true: Actual prices (EUR/MWh), length N
        y_pred: Forecasted prices (EUR/MWh), length N
        battery_capacity_mwh: Battery energy capacity (MWh)
        battery_power_mw: Battery power rating (MW)
        percentiles: Fraction of hours to target for charging/discharging (e.g., 0.33 for 33%).
        round_trip_efficiency: Efficiency (e.g., 0.90 for 90%)

    Returns:
        float: Net profit/loss in EUR (positive = profit)
    """
    # Standard input conversion (retained for robustness)
    if isinstance(y_true, (pl.Series, list)):
        y_true = np.array(y_true)
    if isinstance(y_pred, (pl.Series, list)):
        y_pred = np.array(y_pred)

    if len(y_true) != len(y_pred) or len(y_true) == 0:
        return 0.0

    n_hours = len(y_true)

    # --- 1. Determine Trading Actions & Prioritization ---

    # Calculate the number of charge/discharge hours to target
    n_hours_to_select = max(1, int(np.ceil(n_hours * percentiles)))

    # Determine thresholds and masks
    charge_threshold = np.percentile(y_pred, percentiles * 100)
    discharge_threshold = np.percentile(y_pred, 100 - (percentiles * 100))

    # Identify ALL hours that meet the price criteria
    charge_indices_all = np.where(y_pred <= charge_threshold)[0]
    discharge_indices_all = np.where(y_pred >= discharge_threshold)[0]

    # Sort and limit indices based on predicted opportunity (finer greedy strategy)

    # Charge: Sort by ascending predicted price (cheapest first)
    charge_prices_pred = y_pred[charge_indices_all]
    charge_order = np.argsort(charge_prices_pred)
    charge_indices = charge_indices_all[charge_order][:n_hours_to_select]

    # Discharge: Sort by descending predicted price (most expensive first)
    discharge_prices_pred = y_pred[discharge_indices_all]
    discharge_order = np.argsort(discharge_prices_pred)[::-1]
    discharge_indices = discharge_indices_all[discharge_order][:n_hours_to_select]

    # --- 2. Simulate Trading with Constraints and Efficiency ---

    # Efficiency factors
    # Energy drawn from grid (cost) = Energy stored / RTE
    # Energy sold to grid (revenue) = Energy discharged * RTE

    soc = 0.0  # State of Charge (MWh), starts at 0%
    total_cost = 0.0  # Total EUR spent on charging (negative of profit)

    max_energy_per_hour = battery_power_mw  # MWh/h (since dt=1h)

    # Execute all charging (prioritized by price)
    for idx in charge_indices:
        price_actual = y_true[idx]

        # Calculate limits on the energy *drawn from the grid* (max_charge_mwh)

        # 1. Power Limit: max_energy_per_hour
        # 2. Capacity Limit (must account for RTE to hit 100%):
        #    Energy required to fill battery = (battery_capacity_mwh - soc) / round_trip_efficiency

        max_charge_mwh_drawn = min(max_energy_per_hour, (battery_capacity_mwh - soc) / round_trip_efficiency)

        if max_charge_mwh_drawn > 0:
            # Actual energy stored (after efficiency loss)
            charge_amount_stored = max_charge_mwh_drawn * round_trip_efficiency

            soc += charge_amount_stored
            total_cost += max_charge_mwh_drawn * price_actual  # Cost is based on energy drawn

    # Execute all discharging (prioritized by price)
    for idx in discharge_indices:
        price_actual = y_true[idx]

        # Calculate limits on the energy *drawn from the battery* (max_discharge_mwh)

        # 1. Power Limit: max_energy_per_hour
        # 2. Capacity Limit: energy available in SOC

        max_discharge_mwh_from_soc = min(max_energy_per_hour, soc)

        if max_discharge_mwh_from_soc > 0:
            # Actual energy sold to the grid (after efficiency loss)
            discharge_amount_sold = max_discharge_mwh_from_soc * round_trip_efficiency

            soc -= max_discharge_mwh_from_soc  # Energy removed from SOC
            total_cost -= discharge_amount_sold * price_actual  # Revenue is based on energy sold

    # PnL = Revenue - Cost = -total_cost
    pnl_eur = -total_cost

    return pnl_eur


class SimpleBatterySimulator:
    """
    Stateful simulator for battery trading evaluation.

    This class wraps the functional API for users who prefer
    object-oriented interface or need to track multiple simulations.

    Example:
        >>> simulator = SimpleBatterySimulator(
        ...     battery_capacity_mwh=2.0,
        ...     battery_power_mw=1.0
        ... )
        >>> pnl = simulator.calculate_pnl(y_true, y_pred)
    """

    def __init__(
        self,
        battery_capacity_mwh: float = 1.0,
        battery_power_mw: float = 1.0,
    ):
        """
        Initialize simulator with battery parameters.

        Args:
            battery_capacity_mwh: Battery energy capacity (MWh)
            battery_power_mw: Battery power rating (MW)
        """
        self.battery_capacity_mwh = battery_capacity_mwh
        self.battery_power_mw = battery_power_mw

    def calculate_pnl(
        self,
        y_true: pl.Series | np.ndarray | list,
        y_pred: pl.Series | np.ndarray | list,
    ) -> float:
        """
        Calculate PnL from greedy battery trading strategy.

        Args:
            y_true: Actual prices (EUR/MWh)
            y_pred: Forecasted prices (EUR/MWh)

        Returns:
            float: Net profit/loss in EUR
        """
        return simulated_trading_pnl(
            y_true=y_true,
            y_pred=y_pred,
            battery_capacity_mwh=self.battery_capacity_mwh,
            battery_power_mw=self.battery_power_mw,
        )
