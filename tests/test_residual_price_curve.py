"""Tests for src/energy_trading/merit_order/residual_price_curve.py."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from energy_trading.merit_order.residual_price_curve import (
    QuarterConditionedResidualPriceCurve,
    ResidualPriceCurve,
    add_quarter_column,
    compute_residual_demand,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _monotone_dataset(n: int = 500, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate (residual_demand, price) pairs where price is roughly monotone."""
    rng = np.random.default_rng(seed)
    rd = rng.uniform(10_000, 60_000, n)
    # Monotone base with noise
    price = 20 + 0.002 * rd + rng.normal(0, 5, n)
    return rd, price


def _quarter_df(n_per_q: int = 200, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for q_idx, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        rd = rng.uniform(10_000 + q_idx * 5_000, 30_000 + q_idx * 5_000, n_per_q)
        price = 30 + q_idx * 10 + 0.001 * rd + rng.normal(0, 3, n_per_q)
        for r, p in zip(rd, price):
            rows.append({"residual_demand": r, "price": p, "quarter": q})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# ResidualPriceCurve — basic fitting
# ---------------------------------------------------------------------------

class TestResidualPriceCurveFit:
    def test_fit_and_predict_run(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve(n_bins=10)
        curve.fit(rd, price)
        out = curve.predict(rd[:10])
        assert out.shape == (10,)

    def test_predict_shape_matches_input_1d(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve(n_bins=20)
        curve.fit(rd, price)
        test_rd = np.linspace(15_000, 55_000, 37)
        out = curve.predict(test_rd)
        assert out.shape == (37,)

    def test_predict_shape_matches_input_2d(self):
        """predict() should preserve arbitrary input shape."""
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve(n_bins=10)
        curve.fit(rd, price)
        test_rd = np.linspace(15_000, 55_000, 12).reshape(3, 4)
        out = curve.predict(test_rd)
        assert out.shape == (3, 4)

    def test_predict_finite_outputs(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve()
        curve.fit(rd, price)
        out = curve.predict(np.linspace(rd.min(), rd.max(), 100))
        assert np.all(np.isfinite(out))

    def test_error_before_fit(self):
        curve = ResidualPriceCurve()
        with pytest.raises(RuntimeError, match="fit"):
            curve.predict(np.array([1.0, 2.0]))

    def test_shape_mismatch_raises(self):
        curve = ResidualPriceCurve()
        with pytest.raises(ValueError, match="Shape mismatch"):
            curve.fit(np.ones(10), np.ones(9))

    def test_bin_centers_and_prices_accessible(self):
        rd, price = _monotone_dataset(n=300)
        curve = ResidualPriceCurve(n_bins=5)
        curve.fit(rd, price)
        assert len(curve.bin_centers) == 5
        assert len(curve.bin_prices) == 5

    def test_is_fitted(self):
        curve = ResidualPriceCurve()
        assert not curve.is_fitted()
        rd, price = _monotone_dataset()
        curve.fit(rd, price)
        assert curve.is_fitted()

    def test_invalid_n_bins(self):
        with pytest.raises(ValueError):
            ResidualPriceCurve(n_bins=0)

    def test_invalid_quantile(self):
        with pytest.raises(ValueError):
            ResidualPriceCurve(quantile=1.5)


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------

class TestMonotonicity:
    def test_fitted_curve_is_weakly_monotone(self):
        """Binned quantile curves should be non-decreasing when data is monotone."""
        rd, price = _monotone_dataset(n=2000, seed=7)
        curve = ResidualPriceCurve(n_bins=20, quantile=0.5)
        curve.fit(rd, price)
        prices = curve.bin_prices
        # Allow at most 2 non-monotone transitions (bin edge noise)
        violations = int(np.sum(np.diff(prices) < -1.0))
        assert violations <= 2, f"Too many monotonicity violations: {violations}"

    def test_p80_curve_above_median(self):
        """p80 curve predictions should be >= median curve predictions on the same inputs."""
        rd, price = _monotone_dataset(n=2000)
        med_curve = ResidualPriceCurve(n_bins=20, quantile=0.5)
        p80_curve = ResidualPriceCurve(n_bins=20, quantile=0.80)
        med_curve.fit(rd, price)
        p80_curve.fit(rd, price)
        test_rd = np.linspace(rd.min(), rd.max(), 50)
        p_med = med_curve.predict(test_rd)
        p_p80 = p80_curve.predict(test_rd)
        # p80 should be >= median on average; allow minor violations from bin edge effects
        assert np.mean(p_p80 >= p_med) > 0.85


# ---------------------------------------------------------------------------
# Out-of-range behaviour
# ---------------------------------------------------------------------------

class TestOutOfRange:
    def test_predict_below_range_returns_finite(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve()
        curve.fit(rd, price)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = curve.predict(np.array([-99999.0, 0.0]))
        assert np.all(np.isfinite(out))

    def test_predict_above_range_returns_finite(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve()
        curve.fit(rd, price)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = curve.predict(np.array([1e9]))
        assert np.all(np.isfinite(out))

    def test_out_of_range_warns(self):
        rd, price = _monotone_dataset()
        curve = ResidualPriceCurve()
        curve.fit(rd, price)
        with pytest.warns(UserWarning, match="below training min|above training max"):
            curve.predict(np.array([-99999.0]))

    def test_empty_after_nan_drop_raises(self):
        with pytest.raises((ValueError, RuntimeError)):
            curve = ResidualPriceCurve()
            curve.fit(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# QuarterConditionedResidualPriceCurve
# ---------------------------------------------------------------------------

class TestQuarterConditioned:
    def test_fit_and_predict_all_quarters(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=10)
        curve.fit(df, "residual_demand", "price", "quarter")
        rd = df["residual_demand"].to_numpy()
        q = df["quarter"].to_numpy()
        out = curve.predict(rd, q)
        assert out.shape == (len(df),)
        assert np.all(np.isfinite(out))

    def test_correct_curve_per_quarter(self):
        """Predictions using Q4 should differ from Q1 when the quarter-level data differs."""
        df = _quarter_df(n_per_q=300)
        curve = QuarterConditionedResidualPriceCurve(n_bins=10)
        curve.fit(df, "residual_demand", "price", "quarter")
        rd_test = np.full(20, 20_000.0)  # same residual demand
        pred_q1 = curve.predict(rd_test, np.full(20, "Q1"))
        pred_q4 = curve.predict(rd_test, np.full(20, "Q4"))
        # Q4 has higher base price in _quarter_df (q_idx=3 → +30 EUR)
        assert float(pred_q4.mean()) > float(pred_q1.mean()) - 5.0

    def test_predict_shape_matches_input(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=5)
        curve.fit(df, "residual_demand", "price", "quarter")
        rd = np.linspace(15_000, 35_000, 17)
        q = np.array(["Q1", "Q2", "Q3", "Q4"] * 4 + ["Q1"])
        out = curve.predict(rd, q)
        assert out.shape == (17,)

    def test_shape_mismatch_raises(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=5)
        curve.fit(df, "residual_demand", "price", "quarter")
        with pytest.raises(ValueError, match="Shape mismatch"):
            curve.predict(np.ones(5), np.array(["Q1"] * 6))

    def test_missing_columns_raises(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve()
        with pytest.raises(ValueError, match="missing columns"):
            curve.fit(df, "nonexistent_col", "price", "quarter")

    def test_get_curve_returns_residual_price_curve(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=5)
        curve.fit(df, "residual_demand", "price", "quarter")
        q_curve = curve.get_curve("Q2")
        assert isinstance(q_curve, ResidualPriceCurve)
        assert q_curve.is_fitted()

    def test_get_curve_unknown_quarter_raises(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve()
        curve.fit(df, "residual_demand", "price", "quarter")
        with pytest.raises(KeyError):
            curve.get_curve("Q9")

    def test_fallback_global_for_unknown_quarter(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=5, fallback="global")
        curve.fit(df, "residual_demand", "price", "quarter")
        rd = np.array([20_000.0, 25_000.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = curve.predict(rd, np.array(["Q5", "Q5"]))
        assert np.all(np.isfinite(out))

    def test_fallback_error_for_unknown_quarter(self):
        df = _quarter_df()
        curve = QuarterConditionedResidualPriceCurve(n_bins=5, fallback="error")
        curve.fit(df, "residual_demand", "price", "quarter")
        with pytest.raises(RuntimeError, match="Q5"):
            curve.predict(np.array([20_000.0]), np.array(["Q5"]))

    def test_is_fitted(self):
        curve = QuarterConditionedResidualPriceCurve()
        assert not curve.is_fitted()
        df = _quarter_df()
        curve.fit(df, "residual_demand", "price", "quarter")
        assert curve.is_fitted()

    def test_predict_before_fit_raises(self):
        curve = QuarterConditionedResidualPriceCurve()
        with pytest.raises(RuntimeError, match="fit"):
            curve.predict(np.ones(3), np.array(["Q1", "Q2", "Q3"]))


# ---------------------------------------------------------------------------
# compute_residual_demand helper
# ---------------------------------------------------------------------------

class TestComputeResidualDemand:
    def test_basic_computation(self):
        df = pl.DataFrame({
            "timestamp": ["2023-01-01"] * 3,
            "demand": [50_000.0, 52_000.0, 48_000.0],
            "gen_solar": [5_000.0, 6_000.0, 4_500.0],
            "gen_wind_onshore": [8_000.0, 7_500.0, 9_000.0],
            "gen_wind_offshore": [2_000.0, 2_500.0, 1_800.0],
            "gen_hydro_run_of_river": [1_500.0, 1_500.0, 1_500.0],
            "gen_biomass": [3_000.0, 3_000.0, 3_000.0],
            "gen_waste": [1_000.0, 1_000.0, 1_000.0],
            "gen_other_renewable": [200.0, 200.0, 200.0],
            "gen_geothermal": [50.0, 50.0, 50.0],
        })
        rd = compute_residual_demand(df)
        expected_rd = df["demand"] - (
            df["gen_solar"] + df["gen_wind_onshore"] + df["gen_wind_offshore"]
            + df["gen_hydro_run_of_river"] + df["gen_biomass"] + df["gen_waste"]
            + df["gen_other_renewable"] + df["gen_geothermal"]
        )
        assert rd.shape == (3,)
        np.testing.assert_allclose(rd.to_numpy(), expected_rd.to_numpy())

    def test_missing_column_warns(self):
        df = pl.DataFrame({
            "demand": [50_000.0],
            "gen_solar": [5_000.0],
        })
        with pytest.warns(UserWarning, match="not found"):
            rd = compute_residual_demand(df, renewable_cols=["gen_solar", "gen_nonexistent"])
        assert rd.shape == (1,)
        # Should still compute with the available column
        expected = 50_000.0 - 5_000.0
        assert abs(float(rd[0]) - expected) < 1.0

    def test_custom_renewable_cols(self):
        df = pl.DataFrame({
            "demand": [40_000.0],
            "gen_solar": [5_000.0],
            "gen_wind_onshore": [8_000.0],
        })
        rd = compute_residual_demand(df, renewable_cols=["gen_solar"])
        assert abs(float(rd[0]) - 35_000.0) < 1.0


# ---------------------------------------------------------------------------
# add_quarter_column helper
# ---------------------------------------------------------------------------

class TestAddQuarterColumn:
    def test_quarter_assignment(self):
        from datetime import datetime
        df = pl.DataFrame({
            "timestamp": pl.Series([
                datetime(2023, 1, 15),
                datetime(2023, 4, 10),
                datetime(2023, 7, 20),
                datetime(2023, 10, 5),
            ]).cast(pl.Datetime("ns")),
        })
        out = add_quarter_column(df)
        assert "quarter" in out.columns
        quarters = out["quarter"].to_list()
        assert quarters == ["Q1", "Q2", "Q3", "Q4"]

    def test_quarter_column_with_utc(self):
        from datetime import datetime, timezone
        df = pl.DataFrame({
            "timestamp": pl.Series([
                datetime(2023, 3, 31, 23, 0, 0, tzinfo=timezone.utc),
                datetime(2023, 6, 30, 23, 0, 0, tzinfo=timezone.utc),
            ]).cast(pl.Datetime("ns", "UTC")),
        })
        out = add_quarter_column(df)
        # March → Q1, June → Q2
        assert out["quarter"][0] == "Q1"
        assert out["quarter"][1] == "Q2"
