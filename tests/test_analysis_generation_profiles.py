"""Tests for analysis/generation_profiles.py."""

from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import pytest

from energy_trading.analysis.generation_profiles import compute_generation_profiles


def _make_df() -> pl.DataFrame:
    """Minimal test DataFrame with two years of hourly data."""
    import numpy as np

    rng = np.random.default_rng(42)
    n = 24 * 365 * 2  # 2 years of hourly data
    start = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [start.replace(hour=0) for _ in range(n)]
    # Build a proper datetime range
    from datetime import timedelta

    timestamps = [start + timedelta(hours=i) for i in range(n)]

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "gen_solar": rng.uniform(0, 30_000, n),
            "gen_wind_onshore": rng.uniform(0, 50_000, n),
        }
    ).with_columns(pl.col("timestamp").cast(pl.Datetime("ns", "UTC")))


def test_hour_groupby_shape():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar", "gen_wind_onshore"], "hour")
    # 24 hours × 2 plants × 7 statistics
    assert len(result) == 24 * 2 * 7
    assert set(result.columns) == {"plant", "groupby_level", "period_value", "statistic", "value"}


def test_year_week_groupby_has_correct_level():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar"], "year_week")
    assert all(result["groupby_level"] == "year_week")
    # period_value should look like "2020-01"
    sample = result["period_value"][0]
    parts = sample.split("-")
    assert len(parts) == 2
    assert parts[0] in {"2020", "2021"}


def test_year_hour_groupby_has_correct_level():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar"], "year_hour")
    assert all(result["groupby_level"] == "year_hour")
    # Should have 2 years × 24 hours × 7 stats
    assert len(result) == 2 * 24 * 7


def test_statistics_present():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar"], "hour")
    stats = set(result["statistic"].to_list())
    assert stats == {"mean", "std", "p10", "p25", "p50", "p75", "p90"}


def test_mean_is_positive():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar"], "hour")
    means = result.filter(pl.col("statistic") == "mean")["value"]
    assert (means > 0).all()


def test_missing_plant_col_skipped():
    df = _make_df()
    result = compute_generation_profiles(df, ["gen_solar", "gen_nuclear"], "hour")
    plants = set(result["plant"].to_list())
    assert "gen_solar" in plants
    assert "gen_nuclear" not in plants


def test_invalid_groupby_raises():
    df = _make_df()
    with pytest.raises(ValueError):
        compute_generation_profiles(df, ["gen_solar"], "bad_key")  # type: ignore[arg-type]


def test_missing_timestamp_raises():
    df = pl.DataFrame({"gen_solar": [1.0, 2.0]})
    with pytest.raises(ValueError, match="timestamp"):
        compute_generation_profiles(df, ["gen_solar"], "hour")
