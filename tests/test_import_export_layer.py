"""
Tests for src/energy_trading/merit_order/import_export_layer.py

Covers:
- sign convention (import_positive vs export_positive)
- clipping (clip_min, clip_max)
- no-time-travel behaviour (output is hourly and only uses realised data)
- empty input raises ValueError
- Series and DataFrame inputs
- Polars DataFrame input
- convenience wrappers for net_position and import API outputs
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

from energy_trading.merit_order.import_export_layer import (
    net_import_from_entsoe_import,
    net_import_from_entsoe_net_position,
    standardise_net_import,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_15min_series(n_hours: int = 24, base_value: float = 3000.0) -> pd.Series:
    """15-minute resolution pandas Series with UTC-aware index."""
    idx = pd.date_range("2023-01-01", periods=n_hours * 4, freq="15min", tz="UTC")
    values = np.linspace(base_value, base_value + 1000.0, len(idx))
    return pd.Series(values, index=idx, name="value")


def _make_hourly_series(n_hours: int = 48, base_value: float = 5000.0) -> pd.Series:
    """Hourly pandas Series (Berlin tz, matching entsoe-py output)."""
    idx = pd.date_range("2023-01-01", periods=n_hours, freq="h", tz="Europe/Berlin")
    values = np.full(n_hours, base_value)
    return pd.Series(values, index=idx, name="net_position")


def _make_import_df(n_hours: int = 24, import_value: float = 2000.0) -> pd.DataFrame:
    """DataFrame mimicking ``query_import`` output (hourly, ``sum`` column)."""
    idx = pd.date_range("2023-01-01", periods=n_hours * 4, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "FR": np.full(len(idx), import_value * 0.4),
            "NL": np.full(len(idx), import_value * 0.3),
            "AT": np.full(len(idx), import_value * 0.3),
            "sum": np.full(len(idx), import_value),
        },
        index=idx,
    )
    return df


# ---------------------------------------------------------------------------
# Basic output contract
# ---------------------------------------------------------------------------

class TestOutputContract:
    def test_returns_polars_dataframe(self):
        s = _make_hourly_series()
        result = standardise_net_import(s)
        assert isinstance(result, pl.DataFrame)

    def test_has_required_columns(self):
        s = _make_hourly_series()
        result = standardise_net_import(s)
        assert "timestamp" in result.columns
        assert "net_import_mw" in result.columns

    def test_output_is_hourly(self):
        s = _make_15min_series(n_hours=48)
        result = standardise_net_import(s)
        ts = result["timestamp"].to_list()
        diffs = [(ts[i + 1] - ts[i]).total_seconds() for i in range(len(ts) - 1)]
        assert all(d == 3600.0 for d in diffs), "Output must be strictly hourly"

    def test_timestamp_is_utc(self):
        # input has Europe/Berlin tz
        s = _make_hourly_series()
        result = standardise_net_import(s)
        tz_str = str(result.schema["timestamp"].time_zone)
        assert tz_str == "UTC"

    def test_no_nans_for_clean_input(self):
        s = _make_hourly_series(n_hours=48)
        result = standardise_net_import(s)
        assert result["net_import_mw"].null_count() == 0


# ---------------------------------------------------------------------------
# Sign convention
# ---------------------------------------------------------------------------

class TestSignConvention:
    """
    import_positive  → positive value means net import into the zone.
    export_positive  → positive value means net export from the zone.

    standardise_net_import does NOT automatically flip signs — the caller
    is responsible for flipping before calling (or using the convenience
    wrappers).  The sign_convention parameter records the intended semantic
    but does not transform values by itself.
    """

    def test_import_positive_leaves_values_unchanged(self):
        s = pd.Series(
            [1000.0, 2000.0, -500.0],
            index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s, sign_convention="import_positive")
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([1000.0, 2000.0, -500.0])

    def test_export_positive_leaves_values_unchanged(self):
        s = pd.Series(
            [1000.0, 2000.0, -500.0],
            index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s, sign_convention="export_positive")
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([1000.0, 2000.0, -500.0])

    def test_invalid_sign_convention_raises(self):
        s = _make_hourly_series()
        with pytest.raises(ValueError, match="sign_convention"):
            standardise_net_import(s, sign_convention="bad_value")  # type: ignore[arg-type]

    def test_net_position_wrapper_negates_for_import_positive(self):
        """query_net_position is export-positive; wrapper must negate."""
        s = pd.Series(
            [3000.0, -1000.0],
            index=pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC"),
        )
        result = net_import_from_entsoe_net_position(s, sign_convention="import_positive")
        values = result["net_import_mw"].to_list()
        # +3000 export → -3000 import; -1000 export → +1000 import
        assert values == pytest.approx([-3000.0, 1000.0])

    def test_net_position_wrapper_does_not_negate_for_export_positive(self):
        s = pd.Series(
            [3000.0, -1000.0],
            index=pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC"),
        )
        result = net_import_from_entsoe_net_position(s, sign_convention="export_positive")
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([3000.0, -1000.0])

    def test_import_wrapper_leaves_sum_positive(self):
        """query_import sum is already positive (import-positive)."""
        df = _make_import_df(n_hours=4, import_value=2000.0)
        result = net_import_from_entsoe_import(df, sign_convention="import_positive")
        assert (result["net_import_mw"] >= 0).all()

    def test_import_wrapper_export_positive_negates(self):
        df = _make_import_df(n_hours=4, import_value=2000.0)
        result = net_import_from_entsoe_import(df, sign_convention="export_positive")
        assert (result["net_import_mw"] <= 0).all()


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------

class TestClipping:
    def test_clip_min(self):
        s = pd.Series(
            [-5000.0, 100.0, 3000.0],
            index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s, clip_min=0.0)
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([0.0, 100.0, 3000.0])

    def test_clip_max(self):
        s = pd.Series(
            [100.0, 1000.0, 20000.0],
            index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s, clip_max=5000.0)
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([100.0, 1000.0, 5000.0])

    def test_clip_min_and_max(self):
        s = pd.Series(
            [-1000.0, 500.0, 9000.0],
            index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s, clip_min=0.0, clip_max=5000.0)
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([0.0, 500.0, 5000.0])

    def test_no_clip_by_default(self):
        s = pd.Series(
            [-50000.0, 50000.0],
            index=pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC"),
        )
        result = standardise_net_import(s)
        values = result["net_import_mw"].to_list()
        assert values == pytest.approx([-50000.0, 50000.0])


# ---------------------------------------------------------------------------
# No-time-travel behaviour
# ---------------------------------------------------------------------------

class TestNoTimeTravelBehaviour:
    """
    The import/export layer only standardises historical/realised flow data.
    It must not shift timestamps or introduce look-ahead.

    We verify this by checking that the output timestamps match the resampled
    input timestamps exactly — no future-leaking shifts are applied.
    """

    def test_output_timestamps_match_input_period_starts(self):
        """Resampled hourly output should align with period start of input."""
        idx = pd.date_range("2023-06-15 08:00", periods=8, freq="15min", tz="UTC")
        s = pd.Series(np.ones(8) * 1000.0, index=idx)
        result = standardise_net_import(s)
        # 8 x 15min = 2 hours → expect 2 hourly timestamps
        assert len(result) == 2
        first_ts = result["timestamp"].to_list()[0]
        # First hourly bin is 08:00 UTC
        import datetime
        expected_first = datetime.datetime(2023, 6, 15, 8, 0, tzinfo=datetime.timezone.utc)
        assert first_ts == expected_first

    def test_no_future_data_injected(self):
        """Standardised series must not contain timestamps beyond last input."""
        n_hours = 10
        idx = pd.date_range("2023-01-01", periods=n_hours, freq="h", tz="UTC")
        s = pd.Series(np.ones(n_hours) * 1000.0, index=idx)
        result = standardise_net_import(s)
        last_input_ts = idx[-1].to_pydatetime()
        last_output_ts = result["timestamp"].to_list()[-1]
        assert last_output_ts <= last_input_ts


# ---------------------------------------------------------------------------
# Input format variants
# ---------------------------------------------------------------------------

class TestInputFormats:
    def test_pandas_series(self):
        s = _make_hourly_series()
        result = standardise_net_import(s)
        assert len(result) > 0

    def test_pandas_dataframe_with_value_col(self):
        idx = pd.date_range("2023-01-01", periods=24, freq="h", tz="UTC")
        df = pd.DataFrame({"my_flow": np.ones(24) * 2000.0, "other": np.zeros(24)}, index=idx)
        result = standardise_net_import(df, value_col="my_flow")
        assert result["net_import_mw"].to_list() == pytest.approx([2000.0] * 24)

    def test_polars_dataframe(self):
        import datetime
        timestamps = [
            datetime.datetime(2023, 1, 1, h, 0, tzinfo=datetime.timezone.utc)
            for h in range(24)
        ]
        pl_df = pl.DataFrame(
            {"timestamp": timestamps, "net_import_mw": [float(i * 100) for i in range(24)]}
        )
        result = standardise_net_import(pl_df, timestamp_col="timestamp", value_col="net_import_mw")
        assert isinstance(result, pl.DataFrame)
        assert len(result) == 24

    def test_15min_series_is_resampled_to_hourly(self):
        s = _make_15min_series(n_hours=24)
        result = standardise_net_import(s)
        assert len(result) == 24

    def test_empty_input_raises_value_error(self):
        s = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
        with pytest.raises(ValueError, match="empty"):
            standardise_net_import(s)

    def test_missing_value_col_raises(self):
        idx = pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC")
        df = pd.DataFrame({"a": [1.0, 2.0]}, index=idx)
        with pytest.raises(ValueError):
            standardise_net_import(df, value_col="does_not_exist")
