"""Day-ahead walk-forward backtest: one fold per delivery day, scored by dispatch PnL.

Protocol
--------
For each delivery day D (a local calendar day in ``config.timezone``):

* The forecast origin is D 00:00 local time. Day-ahead prices for D-1 are published on D-2,
  so at bid time (before 12:00 on D-1) every price up to the origin is known. Models train on
  the ``train_days`` before the origin.
* The model forecasts ``horizon`` hours from the origin; the hours whose local date is D
  (23, 24 or 25 of them) are the delivery window.
* The MILP dispatches the battery against the forecast for the delivery window, starting
  empty and ending at least empty. The schedule is then repriced at actual prices.
* The oracle runs the same MILP on actual prices. Capture is realised PnL over oracle PnL.

Covariate models must only use information available at bid time. Lags of measured series
(demand, generation) must reach back at least 37 hours from every delivery hour; price lags
may reach back to the origin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from energy_trading.evaluation.metrics import compute_all_metrics
from energy_trading.evaluation.pnl import greedy_pnl, mip_pnl
from energy_trading.forecast.models.base import IForecaster
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory


@dataclass(frozen=True)
class DayAheadBacktestConfig:
    first_delivery_day: date
    last_delivery_day: date
    timezone: str = "Europe/Berlin"
    train_days: int = 365
    horizon: int = 25
    battery_capacity_mwh: float = 2.0
    battery_power_mw: float = 1.0
    round_trip_efficiency: float = 0.90

    def battery(self) -> BatterySpec:
        leg = float(np.sqrt(self.round_trip_efficiency))
        return BatterySpec(
            name="benchmark",
            capacity_mwh=self.battery_capacity_mwh,
            initial_soc_mwh=0.0,
            max_charge_power_mw=self.battery_power_mw,
            max_discharge_power_mw=self.battery_power_mw,
            eff_charge=leg,
            eff_discharge=leg,
            min_soc_mwh=0.0,
            max_soc_mwh=self.battery_capacity_mwh,
        )


@dataclass(frozen=True)
class DeliveryWindow:
    delivery_day: date
    origin_utc: datetime  # naive UTC, first hour of the delivery day
    hours_utc: list[datetime] = field(default_factory=list)  # naive UTC, delivery hours in order


def delivery_windows(config: DayAheadBacktestConfig) -> list[DeliveryWindow]:
    """Delivery windows for every local day in the configured range, in naive UTC."""
    tz = ZoneInfo(config.timezone)
    utc = ZoneInfo("UTC")
    windows = []
    day = config.first_delivery_day
    while day <= config.last_delivery_day:
        start = datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(utc)
        nxt = day + timedelta(days=1)
        end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz).astimezone(utc)
        n_hours = int((end - start).total_seconds() // 3600)
        hours = [(start + timedelta(hours=h)).replace(tzinfo=None) for h in range(n_hours)]
        windows.append(DeliveryWindow(delivery_day=day, origin_utc=hours[0], hours_utc=hours))
        day = nxt
    return windows


def solve_dispatch(prices: np.ndarray, hours: list[datetime], battery: BatterySpec) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic MILP schedule (charge, discharge) for one price trajectory."""
    ds = np.array(hours, dtype="datetime64[ns]")
    trajectory = PriceTrajectory(ds=ds, prices=np.asarray(prices, dtype=float), freq="1h")
    result = BatteryOptimizer([battery], OptimizationInput([trajectory])).solve()
    return result.charge[0, 0], result.discharge[0, 0]


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run_fold(
    model_factory: Callable[[], IForecaster],
    data: pl.DataFrame,
    window: DeliveryWindow,
    config: DayAheadBacktestConfig,
) -> tuple[dict, pl.DataFrame]:
    """Fit, forecast, dispatch and score one model on one delivery day.

    ``data`` must have a naive-UTC hourly ``ds`` column and a ``price`` column.
    Returns one metrics row and the per-hour forecast frame.
    """
    battery = config.battery()
    train_start = window.origin_utc - timedelta(days=config.train_days)
    train_df = data.filter((pl.col("ds") >= train_start) & (pl.col("ds") < window.origin_utc))
    actual_df = data.filter(pl.col("ds").is_in(window.hours_utc)).sort("ds")
    if actual_df.height != len(window.hours_utc):
        raise ValueError(f"{window.delivery_day}: {actual_df.height} actual hours, expected {len(window.hours_utc)}")

    model = model_factory()
    t0 = perf_counter()
    model.fit(train_df)
    fit_s = perf_counter() - t0
    result = model.predict(horizon=config.horizon)

    forecast_df = result.forecast_df.select("ds", "price").with_columns(pl.col("ds").cast(pl.Datetime("us")))
    joined = actual_df.select("ds", pl.col("price").alias("actual")).with_columns(pl.col("ds").cast(pl.Datetime("us")))
    joined = joined.join(forecast_df.rename({"price": "forecast"}), on="ds", how="left")
    if joined["forecast"].null_count() > 0:
        raise ValueError(f"{window.delivery_day}: forecast does not cover the delivery window")

    actual = joined["actual"].to_numpy()
    forecast = joined["forecast"].to_numpy()
    charge, discharge = solve_dispatch(forecast, window.hours_utc, battery)
    oracle_charge, oracle_discharge = solve_dispatch(actual, window.hours_utc, battery)

    row = {
        "delivery_day": window.delivery_day,
        "model_name": model.model_name,
        "n_hours": len(actual),
        "pnl_eur": mip_pnl(actual, charge, discharge),
        "oracle_pnl_eur": mip_pnl(actual, oracle_charge, oracle_discharge),
        "greedy_pnl_eur": greedy_pnl(actual, forecast, battery),
        "spearman": _spearman(actual, forecast),
        "throughput_mwh": float(np.sum(discharge)),
        "fit_s": fit_s,
        **compute_all_metrics(actual, forecast),
    }
    hourly = joined.with_columns(
        pl.lit(window.delivery_day).alias("delivery_day"),
        pl.lit(model.model_name).alias("model_name"),
        pl.Series("charge_mw", charge),
        pl.Series("discharge_mw", discharge),
    )
    return row, hourly


def bootstrap_capture(
    pnl: np.ndarray, oracle: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Capture ratio sum(pnl) / sum(oracle) with a percentile bootstrap CI over days."""
    pnl = np.asarray(pnl, dtype=float)
    oracle = np.asarray(oracle, dtype=float)
    point = float(pnl.sum() / oracle.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pnl), size=(n_boot, len(pnl)))
    ratios = pnl[idx].sum(axis=1) / oracle[idx].sum(axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean daily difference a - b with a percentile bootstrap CI over days (same days for both)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def max_drawdown(daily: np.ndarray) -> float:
    """Largest fall of the cumulative sum of ``daily`` from its running peak (0 if it never falls)."""
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(daily, dtype=float))])
    return float((np.maximum.accumulate(cum) - cum).max())


def daily_pnl_distribution(
    pnl: np.ndarray, oracle: np.ndarray, baseline: np.ndarray | None = None, tail: float = 0.05
) -> dict[str, float]:
    """Distribution and path statistics of daily PnL, in EUR per day unless noted.

    Days must be in chronological order for the drawdown figures. ``tail_mean`` is the mean of the
    worst ``tail`` share of days (expected shortfall of daily PnL). With a ``baseline`` the result
    also describes the daily difference ``pnl - baseline``: its median, the share of days the model
    earns strictly more, and the drawdown of the cumulative difference (how far the model fell
    behind the baseline from its best point).
    """
    pnl = np.asarray(pnl, dtype=float)
    oracle = np.asarray(oracle, dtype=float)
    p5, p25, p50, p75, p95 = np.percentile(pnl, [5, 25, 50, 75, 95])
    n_tail = max(1, int(np.ceil(tail * len(pnl))))
    shortfall = oracle - pnl
    out = {
        "mean": float(pnl.mean()),
        "p5": float(p5),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p95": float(p95),
        "worst_day": float(pnl.min()),
        "best_day": float(pnl.max()),
        "loss_days": float((pnl < 0).sum()),
        "tail_mean": float(np.sort(pnl)[:n_tail].mean()),
        "max_drawdown": max_drawdown(pnl),
        "shortfall_p50": float(np.median(shortfall)),
        "shortfall_p95": float(np.percentile(shortfall, 95)),
    }
    if baseline is not None:
        diff = pnl - np.asarray(baseline, dtype=float)
        out.update(
            {
                "diff_p50": float(np.median(diff)),
                "win_rate": float((diff > 1e-6).mean()),
                "loss_rate": float((diff < -1e-6).mean()),
                "max_drawdown_vs_baseline": max_drawdown(diff),
            }
        )
    return out
