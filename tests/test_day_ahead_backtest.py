"""Tests for the day-ahead backtest protocol."""

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from energy_trading.evaluation.day_ahead_backtest import (
    DayAheadBacktestConfig,
    bootstrap_capture,
    daily_pnl_distribution,
    delivery_windows,
    max_drawdown,
    paired_bootstrap_diff,
    run_fold,
)
from energy_trading.forecast.models.statistical.seasonal_naive import SeasonalNaive, SimilarDayNaive


def _config(first: date, last: date, **kwargs) -> DayAheadBacktestConfig:
    return DayAheadBacktestConfig(first_delivery_day=first, last_delivery_day=last, **kwargs)


def test_delivery_windows_follow_local_days_and_dst():
    windows = delivery_windows(_config(date(2025, 3, 29), date(2025, 3, 31)))
    assert [len(w.hours_utc) for w in windows] == [24, 23, 24]
    # Berlin midnight is 23:00 UTC in winter and 22:00 UTC in summer.
    assert windows[0].origin_utc == datetime(2025, 3, 28, 23)
    assert windows[2].origin_utc == datetime(2025, 3, 30, 22)

    autumn = delivery_windows(_config(date(2025, 10, 26), date(2025, 10, 26)))
    assert len(autumn[0].hours_utc) == 25


def _synthetic_prices(days: int = 30) -> pl.DataFrame:
    start = datetime(2025, 1, 1)
    hours = days * 24
    ds = [start + timedelta(hours=h) for h in range(hours)]
    # Same daily shape every day in UTC, so yesterday's prices are a perfect forecast.
    shape = 60 + 40 * np.sin(np.arange(hours) * 2 * np.pi / 24)
    return pl.DataFrame({"ds": ds, "price": shape}).with_columns(pl.col("ds").cast(pl.Datetime("us")))


def test_run_fold_perfect_seasonal_forecast_captures_oracle():
    data = _synthetic_prices()
    config = _config(date(2025, 1, 20), date(2025, 1, 20), train_days=14)
    window = delivery_windows(config)[0]

    row, hourly = run_fold(lambda: SeasonalNaive("price", seasonal_period=24, freq="1h"), data, window, config)

    assert row["n_hours"] == 24
    assert row["oracle_pnl_eur"] > 0
    assert row["pnl_eur"] == pytest.approx(row["oracle_pnl_eur"], abs=1e-6)
    assert hourly["forecast"].to_numpy() == pytest.approx(hourly["actual"].to_numpy())
    assert hourly["ds"].min() == window.origin_utc


def test_run_fold_trains_only_on_data_before_origin():
    data = _synthetic_prices()
    config = _config(date(2025, 1, 20), date(2025, 1, 20), train_days=14)
    window = delivery_windows(config)[0]
    seen: dict = {}

    class Spy(SeasonalNaive):
        def fit(self, train_df):
            seen["max_ds"] = train_df["ds"].max()
            seen["min_ds"] = train_df["ds"].min()
            super().fit(train_df)

    run_fold(lambda: Spy("price", seasonal_period=24, freq="1h"), data, window, config)

    assert seen["max_ds"] == window.origin_utc - timedelta(hours=1)
    assert seen["min_ds"] == window.origin_utc - timedelta(days=14)


def test_bootstrap_capture_brackets_point_estimate():
    rng = np.random.default_rng(0)
    oracle = rng.uniform(100, 300, 200)
    pnl = oracle * rng.uniform(0.6, 1.0, 200)
    point, lo, hi = bootstrap_capture(pnl, oracle)
    assert point == pytest.approx(pnl.sum() / oracle.sum())
    assert lo < point < hi


def test_paired_bootstrap_diff_detects_constant_gap():
    a = np.full(50, 10.0) + np.random.default_rng(1).normal(0, 1, 50)
    mean, lo, hi = paired_bootstrap_diff(a, a - 5.0)
    assert mean == pytest.approx(5.0)
    assert lo == pytest.approx(5.0) and hi == pytest.approx(5.0)


def test_similar_day_naive_uses_last_week_on_monday_and_yesterday_midweek():
    start = datetime(2025, 1, 1)  # Wednesday
    ds = [start + timedelta(hours=h) for h in range(21 * 24)]
    data = pl.DataFrame({"ds": ds, "price": np.arange(len(ds), dtype=float)}).with_columns(
        pl.col("ds").cast(pl.Datetime("us"))
    )
    config = _config(date(2025, 1, 20), date(2025, 1, 21), train_days=14)  # Monday, Tuesday
    for window, lag_hours in zip(delivery_windows(config), [168, 24], strict=True):
        _, hourly = run_fold(lambda: SimilarDayNaive("price"), data, window, config)
        expected = hourly["actual"].to_numpy() - lag_hours  # price equals the hour index
        assert hourly["forecast"].to_numpy() == pytest.approx(expected)


def test_max_drawdown_measures_fall_from_running_peak():
    assert max_drawdown(np.array([5.0, -2.0, -3.0, 4.0, -1.0])) == pytest.approx(5.0)
    assert max_drawdown(np.array([1.0, 2.0, 3.0])) == 0.0
    assert max_drawdown(np.array([-2.0, 1.0])) == pytest.approx(2.0)  # losses from the start count


def test_daily_pnl_distribution_quantiles_tail_and_baseline():
    pnl = np.arange(1.0, 21.0) - 3.0  # -2..17
    oracle = pnl + 10.0
    stats = daily_pnl_distribution(pnl, oracle, baseline=pnl - np.where(np.arange(20) < 15, 1.0, -1.0))
    assert stats["p50"] == pytest.approx(np.median(pnl))
    assert stats["worst_day"] == -2.0 and stats["loss_days"] == 2
    assert stats["tail_mean"] == pytest.approx(-2.0)  # worst 5% of 20 days is one day
    assert stats["shortfall_p50"] == pytest.approx(10.0)
    assert stats["win_rate"] == pytest.approx(0.75) and stats["loss_rate"] == pytest.approx(0.25)
    assert stats["max_drawdown_vs_baseline"] == pytest.approx(5.0)
