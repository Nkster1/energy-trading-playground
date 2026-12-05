"""Backwards-compat shim. Import from energy_trading.evaluation.pnl instead."""

import numpy as np
import polars as pl

from energy_trading.evaluation.pnl import _simulate_chronological, greedy_pnl, mip_pnl
from energy_trading.types import BatterySpec


def simulated_trading_pnl(
    y_true,
    y_pred,
    battery_capacity_mwh: float = 2.0,
    battery_power_mw: float = 1.0,
    percentiles: float = 0.33,
    round_trip_efficiency: float = 0.90,
) -> float:
    """Legacy greedy PnL with a round-trip efficiency instead of a BatterySpec.

    Same chronological simulation as ``greedy_pnl``; the round-trip efficiency is split
    evenly across the charge and discharge legs.
    """
    if isinstance(y_true, (pl.Series, list)):
        y_true = np.array(y_true, dtype=float)
    if isinstance(y_pred, (pl.Series, list)):
        y_pred = np.array(y_pred, dtype=float)

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")

    if len(y_true) < 2:
        return 0.0

    n = len(y_true)
    n_sel = max(1, int(np.ceil(n * percentiles)))
    rte = round_trip_efficiency

    charge_threshold = np.percentile(y_pred, percentiles * 100)
    discharge_threshold = np.percentile(y_pred, 100 - percentiles * 100)

    # No spread → no profitable arbitrage
    if discharge_threshold <= charge_threshold:
        return 0.0

    ci_all = np.where(y_pred <= charge_threshold)[0]
    di_all = np.where(y_pred >= discharge_threshold)[0]

    ci = ci_all[np.argsort(y_pred[ci_all])][:n_sel]
    di = di_all[np.argsort(y_pred[di_all])[::-1]][:n_sel]

    leg_eff = float(np.sqrt(rte))
    return _simulate_chronological(
        y_true, ci, di, battery_power_mw, battery_power_mw, leg_eff, leg_eff, 0.0, battery_capacity_mwh
    )


class SimpleBatterySimulator:
    """Backwards-compat wrapper. Use greedy_pnl() directly instead."""

    def __init__(self, battery_capacity_mwh: float = 1.0, battery_power_mw: float = 1.0):
        self.battery_capacity_mwh = battery_capacity_mwh
        self.battery_power_mw = battery_power_mw

    def calculate_pnl(self, y_true, y_pred) -> float:
        return simulated_trading_pnl(y_true, y_pred, self.battery_capacity_mwh, self.battery_power_mw)


__all__ = ["simulated_trading_pnl", "SimpleBatterySimulator", "greedy_pnl", "mip_pnl"]
