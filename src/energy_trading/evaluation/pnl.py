"""PnL evaluation functions for battery arbitrage strategies."""

import numpy as np

from energy_trading.types import BatterySpec


def greedy_pnl(
    actual_prices: np.ndarray,
    forecast_prices: np.ndarray,
    battery: BatterySpec,
    trading_fraction: float = 0.33,
) -> float:
    """Greedy battery PnL: charge in cheapest fraction of hours, discharge in most expensive.

    Uses forecast_prices to decide which hours to trade; actual_prices for realized PnL.

    Args:
        actual_prices: Realized prices (EUR/MWh), shape (H,).
        forecast_prices: Forecasted prices used for trading decisions, shape (H,).
        battery: Battery physical parameters.
        trading_fraction: Fraction of hours to use for charge and discharge (default 0.33).

    Returns:
        Net PnL in EUR (positive = profit).
    """
    if len(actual_prices) != len(forecast_prices) or len(actual_prices) == 0:
        return 0.0

    n = len(actual_prices)
    n_select = max(1, int(np.ceil(n * trading_fraction)))
    rte = battery.eff_charge * battery.eff_discharge

    charge_threshold = np.percentile(forecast_prices, trading_fraction * 100)
    discharge_threshold = np.percentile(forecast_prices, 100 - trading_fraction * 100)

    charge_idx = np.where(forecast_prices <= charge_threshold)[0]
    discharge_idx = np.where(forecast_prices >= discharge_threshold)[0]

    charge_idx = charge_idx[np.argsort(forecast_prices[charge_idx])][:n_select]
    discharge_idx = discharge_idx[np.argsort(forecast_prices[discharge_idx])[::-1]][:n_select]

    soc = 0.0
    total_cost = 0.0
    max_e = battery.max_charge_power_mw  # MWh per hour

    for idx in charge_idx:
        headroom = (battery.capacity_mwh - soc) / rte
        drawn = min(max_e, headroom)
        if drawn > 0:
            soc += drawn * rte
            total_cost += drawn * actual_prices[idx]

    for idx in discharge_idx:
        available = min(battery.max_discharge_power_mw, soc)
        if available > 0:
            sold = available * rte
            soc -= available
            total_cost -= sold * actual_prices[idx]

    return -total_cost


def quantile_filtered_greedy_pnl(
    actual_prices: np.ndarray,
    point_forecast: np.ndarray,
    q20_forecast: np.ndarray,
    q80_forecast: np.ndarray,
    battery: BatterySpec,
    trading_fraction: float = 0.33,
) -> float:
    """Quantile-filtered greedy battery PnL.

    Uses lower-quantile (q20) to select robust charge hours and upper-quantile (q80)
    to select robust discharge hours, reducing the risk of acting on hours that look
    cheap/expensive in expectation but are noisy.

    Charge decision: rank hours by q20 (pessimistic price). The cheapest trading_fraction
    of hours by q20 are charge candidates — these are cheap even in a bad scenario.

    Discharge decision: rank hours by q80 (optimistic price). The most expensive
    trading_fraction of hours by q80 are discharge candidates — these are expensive
    even in an optimistic scenario.

    Both thresholds are still computed from q20/q80 percentiles respectively, so the
    selection criterion is the same percentile cut but applied to the quantile series.

    Args:
        actual_prices: Realized prices (EUR/MWh), shape (H,).
        point_forecast: Point forecast prices, shape (H,). Used as tiebreaker only.
        q20_forecast: 20th-percentile forecast, shape (H,). Used for charge selection.
        q80_forecast: 80th-percentile forecast, shape (H,). Used for discharge selection.
        battery: Battery physical parameters.
        trading_fraction: Fraction of hours to use for charge and discharge (default 0.33).

    Returns:
        Net PnL in EUR (positive = profit).
    """
    n = len(actual_prices)
    if n == 0 or len(point_forecast) != n:
        return 0.0

    n_select = max(1, int(np.ceil(n * trading_fraction)))
    rte = battery.eff_charge * battery.eff_discharge

    # Charge: select hours where q20 is in the bottom trading_fraction
    charge_threshold = np.percentile(q20_forecast, trading_fraction * 100)
    charge_idx_all = np.where(q20_forecast <= charge_threshold)[0]
    charge_idx = charge_idx_all[np.argsort(q20_forecast[charge_idx_all])][:n_select]

    # Discharge: select hours where q80 is in the top trading_fraction
    discharge_threshold = np.percentile(q80_forecast, 100 - trading_fraction * 100)
    discharge_idx_all = np.where(q80_forecast >= discharge_threshold)[0]
    discharge_idx = discharge_idx_all[np.argsort(q80_forecast[discharge_idx_all])[::-1]][:n_select]

    soc = 0.0
    total_cost = 0.0
    max_e = battery.max_charge_power_mw

    for idx in charge_idx:
        headroom = (battery.capacity_mwh - soc) / rte
        drawn = min(max_e, headroom)
        if drawn > 0:
            soc += drawn * rte
            total_cost += drawn * actual_prices[idx]

    for idx in discharge_idx:
        available = min(battery.max_discharge_power_mw, soc)
        if available > 0:
            sold = available * rte
            soc -= available
            total_cost -= sold * actual_prices[idx]

    return -total_cost


def mip_pnl(
    actual_prices: np.ndarray,
    charge: np.ndarray,
    discharge: np.ndarray,
    degradation_cost_per_mwh: float = 0.0,
) -> float:
    """Reprice a pre-computed charge/discharge schedule at actual prices.

    Args:
        actual_prices: Realized prices (EUR/MWh), shape (H,).
        charge: Charge power schedule (MW), shape (H,).
        discharge: Discharge power schedule (MW), shape (H,).
        degradation_cost_per_mwh: Battery degradation cost (EUR/MWh cycled).

    Returns:
        Realized PnL in EUR.
    """
    gross = float(np.sum((discharge - charge) * actual_prices))
    degradation = float(degradation_cost_per_mwh * np.sum(charge + discharge))
    return gross - degradation
