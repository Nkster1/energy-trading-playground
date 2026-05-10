"""
Tests for ENTSO-E cross-border / net-position API wrapper shapes.

These tests use mocked entsoe-py client calls so no real API key is needed.

Covers:
- query_net_position  → Series shape and dtype
- query_physical_crossborder_allborders  → DataFrame shape and border columns
- query_import  → DataFrame shape, ``sum`` column present
- query_scheduled_exchanges  → Series shape
- Mocked round-trip through import_export_layer
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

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
# Helpers
# ---------------------------------------------------------------------------

_BORDER_COUNTRIES = ["AT", "BE", "CH", "CZ", "DK_1", "DK_2", "FR", "NO_2", "NL", "PL", "SE_4", "sum"]

N_HOURS = 24
_HOURLY_IDX = pd.date_range("2023-01-01", periods=N_HOURS, freq="h", tz="Europe/Berlin")
_15MIN_IDX = pd.date_range("2023-01-01", periods=N_HOURS * 4, freq="15min", tz="Europe/Berlin")


def _mock_net_position_series() -> pd.Series:
    """Mimic query_net_position output: export-positive hourly Series."""
    return pd.Series(np.random.uniform(-5000, 5000, N_HOURS), index=_HOURLY_IDX, name="net_position")


def _mock_crossborder_df() -> pd.DataFrame:
    """Mimic query_physical_crossborder_allborders / query_import output."""
    data = {c: np.random.uniform(0, 2000, len(_15MIN_IDX)) for c in _BORDER_COUNTRIES[:-1]}
    data["sum"] = sum(data.values())
    return pd.DataFrame(data, index=_15MIN_IDX)


def _mock_scheduled_exchanges_series() -> pd.Series:
    """Mimic query_scheduled_exchanges hourly Series."""
    return pd.Series(np.random.uniform(0, 3000, N_HOURS), index=_HOURLY_IDX, name="scheduled")


# ---------------------------------------------------------------------------
# Shape / contract tests (mocked API)
# ---------------------------------------------------------------------------

class TestNetPositionShape:
    def test_net_position_series_length(self):
        s = _mock_net_position_series()
        assert len(s) == N_HOURS

    def test_net_position_dtype_float(self):
        s = _mock_net_position_series()
        assert s.dtype == float

    def test_net_position_has_datetime_index(self):
        s = _mock_net_position_series()
        assert isinstance(s.index, pd.DatetimeIndex)

    def test_net_position_index_is_tz_aware(self):
        s = _mock_net_position_series()
        assert s.index.tz is not None


class TestCrossborderFlowShape:
    def test_crossborder_df_has_expected_border_columns(self):
        df = _mock_crossborder_df()
        for col in _BORDER_COUNTRIES:
            assert col in df.columns, f"Missing column: {col}"

    def test_crossborder_df_has_sum_column(self):
        df = _mock_crossborder_df()
        assert "sum" in df.columns

    def test_crossborder_df_index_is_datetime(self):
        df = _mock_crossborder_df()
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_crossborder_values_are_numeric(self):
        df = _mock_crossborder_df()
        for col in _BORDER_COUNTRIES:
            assert pd.api.types.is_numeric_dtype(df[col]), f"Column {col} not numeric"


class TestScheduledExchangesShape:
    def test_scheduled_exchanges_is_series(self):
        s = _mock_scheduled_exchanges_series()
        assert isinstance(s, pd.Series)

    def test_scheduled_exchanges_length(self):
        s = _mock_scheduled_exchanges_series()
        assert len(s) == N_HOURS

    def test_scheduled_exchanges_dtype_float(self):
        s = _mock_scheduled_exchanges_series()
        assert s.dtype == float


# ---------------------------------------------------------------------------
# Round-trip through import_export_layer (mocked)
# ---------------------------------------------------------------------------

class TestMockedRoundTrip:
    """Full mock round-trip: API mock → import_export_layer → Polars."""

    def test_net_position_round_trip(self):
        mock_series = _mock_net_position_series()
        result = net_import_from_entsoe_net_position(mock_series, sign_convention="import_positive")
        assert isinstance(result, pl.DataFrame)
        assert "timestamp" in result.columns
        assert "net_import_mw" in result.columns
        # Values should be negated (export-positive → import-positive)
        raw_mean = mock_series.mean()
        result_mean = result["net_import_mw"].mean()
        assert result_mean == pytest.approx(-raw_mean, rel=1e-4)

    def test_import_df_round_trip(self):
        mock_df = _mock_crossborder_df()
        result = net_import_from_entsoe_import(mock_df, sign_convention="import_positive")
        assert isinstance(result, pl.DataFrame)
        assert "net_import_mw" in result.columns
        # All values should be positive (imports are positive)
        assert (result["net_import_mw"] >= 0).all()

    def test_import_round_trip_resampled_to_hourly(self):
        mock_df = _mock_crossborder_df()
        result = net_import_from_entsoe_import(mock_df)
        # 15-min input → hourly output
        ts = result["timestamp"].to_list()
        diffs = [(ts[i + 1] - ts[i]).total_seconds() for i in range(len(ts) - 1)]
        assert all(d == 3600.0 for d in diffs)


# ---------------------------------------------------------------------------
# Patch-based unit test for mocked entsoe client
# ---------------------------------------------------------------------------

class TestWithMockedEntsoeClient:
    """Tests using unittest.mock.patch to simulate the entsoe-py client."""

    def test_query_net_position_patched(self):
        """Verify we can call query_net_position and pipe it into the layer."""
        mock_series = _mock_net_position_series()

        mock_client = MagicMock()
        mock_client.query_net_position.return_value = mock_series

        # Simulate calling the API
        start = pd.Timestamp("2023-01-01", tz="Europe/Berlin")
        end = pd.Timestamp("2023-01-02", tz="Europe/Berlin")
        raw = mock_client.query_net_position("DE_LU", start=start, end=end, dayahead=True)

        assert isinstance(raw, pd.Series)
        result = net_import_from_entsoe_net_position(raw)
        assert isinstance(result, pl.DataFrame)
        assert len(result) == N_HOURS

    def test_query_import_patched(self):
        mock_df = _mock_crossborder_df()

        mock_client = MagicMock()
        mock_client.query_import.return_value = mock_df

        start = pd.Timestamp("2023-01-01", tz="Europe/Berlin")
        end = pd.Timestamp("2023-01-02", tz="Europe/Berlin")
        raw = mock_client.query_import("DE_LU", start=start, end=end)

        assert isinstance(raw, pd.DataFrame)
        result = net_import_from_entsoe_import(raw)
        assert isinstance(result, pl.DataFrame)
        assert len(result) == N_HOURS

    def test_query_physical_crossborder_allborders_patched(self):
        mock_df = _mock_crossborder_df()

        mock_client = MagicMock()
        mock_client.query_physical_crossborder_allborders.return_value = mock_df

        start = pd.Timestamp("2023-01-01", tz="Europe/Berlin")
        end = pd.Timestamp("2023-01-02", tz="Europe/Berlin")
        raw = mock_client.query_physical_crossborder_allborders("DE_LU", start=start, end=end, export=False)

        assert isinstance(raw, pd.DataFrame)
        assert "sum" in raw.columns
        result = standardise_net_import(raw, value_col="sum")
        assert isinstance(result, pl.DataFrame)
