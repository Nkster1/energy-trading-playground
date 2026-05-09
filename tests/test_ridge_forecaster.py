"""Tests for RidgeForecaster (IForecaster implementation)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_df(n_hours: int = 500, quantity_name: str = "target") -> pl.DataFrame:
    """Create a synthetic hourly time series with ds + target columns."""
    start = dt.datetime(2023, 1, 1, tzinfo=dt.UTC)
    # Simple seasonal + random signal
    rng = np.random.default_rng(42)
    hours = np.arange(n_hours)
    values = (
        0.5 * np.sin(2 * np.pi * hours / 24)           # daily cycle
        + 0.3 * np.sin(2 * np.pi * hours / (24 * 7))   # weekly cycle
        + 0.2 * rng.standard_normal(n_hours)
    )
    values = np.clip(values, 0.0, 1.0)

    ds = [start + dt.timedelta(hours=int(h)) for h in hours]
    return pl.DataFrame({"ds": ds, quantity_name: values.tolist()}).with_columns(
        pl.col("ds").cast(pl.Datetime("ns", "UTC"))
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRidgeForecasterInterface:
    """RidgeForecaster must satisfy the IForecaster protocol."""

    def test_isinstance_iforecaster(self) -> None:
        fc = RidgeForecaster(quantity_name="target")
        assert isinstance(fc, IForecaster)

    def test_model_name_is_string(self) -> None:
        fc = RidgeForecaster(quantity_name="price")
        assert isinstance(fc.model_name, str)
        assert len(fc.model_name) > 0

    def test_model_name_override(self) -> None:
        fc = RidgeForecaster(quantity_name="price", model_name_override="MyRidge")
        assert fc.model_name == "MyRidge"


class TestRidgeForecasterFit:
    """fit() must succeed without error on valid data."""

    def test_fit_no_error(self) -> None:
        df = _make_synthetic_df(500)
        fc = RidgeForecaster(quantity_name="target", max_horizon=24)
        fc.fit(df)  # should not raise

    def test_fit_sets_fitted_flag(self) -> None:
        df = _make_synthetic_df(500)
        fc = RidgeForecaster(quantity_name="target", max_horizon=10)
        assert not fc._is_fitted
        fc.fit(df)
        assert fc._is_fitted

    def test_fit_produces_one_model_per_horizon(self) -> None:
        df = _make_synthetic_df(500)
        horizon = 12
        fc = RidgeForecaster(quantity_name="target", max_horizon=horizon)
        fc.fit(df)
        assert len(fc._models) == horizon
        assert len(fc._scalers) == horizon

    def test_predict_raises_before_fit(self) -> None:
        fc = RidgeForecaster(quantity_name="target", max_horizon=10)
        with pytest.raises(ValueError, match=r"fit\(\)"):
            fc.predict(horizon=5)


class TestRidgeForecasterPredict:
    """predict() must return a correctly-shaped ForecastResult."""

    @pytest.fixture
    def fitted_forecaster(self) -> RidgeForecaster:
        df = _make_synthetic_df(600)
        fc = RidgeForecaster(quantity_name="target", max_horizon=38)
        fc.fit(df)
        return fc

    def test_predict_returns_forecast_result(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        assert isinstance(result, ForecastResult)

    def test_predict_output_shape(self, fitted_forecaster: RidgeForecaster) -> None:
        horizon = 24
        result = fitted_forecaster.predict(horizon=horizon)
        assert len(result.forecast_df) == horizon

    def test_predict_columns(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=10)
        assert "ds" in result.forecast_df.columns
        assert "target" in result.forecast_df.columns

    def test_predict_quantity_name(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=5)
        assert result.quantity_name == "target"

    def test_predict_horizon_38(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=38)
        assert len(result.forecast_df) == 38

    def test_predict_raises_beyond_max_horizon(self, fitted_forecaster: RidgeForecaster) -> None:
        with pytest.raises(ValueError, match="max_horizon"):
            fitted_forecaster.predict(horizon=100)

    def test_predict_values_finite(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        vals = result.forecast_df["target"].to_numpy()
        assert np.isfinite(vals).all(), "Predictions must be finite"

    def test_predict_ds_monotonic(self, fitted_forecaster: RidgeForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        ds = result.forecast_df["ds"].to_list()
        diffs = [(ds[i + 1] - ds[i]).total_seconds() for i in range(len(ds) - 1)]
        assert all(d == 3600.0 for d in diffs), "Future timestamps must be 1h apart"


class TestRidgeForecasterCustomFeatureBuilder:
    """Custom feature_builder is used when injected."""

    def test_custom_feature_builder_called(self) -> None:
        calls = []

        def my_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
            calls.append(1)
            hour = pl.col("ds").dt.hour().cast(pl.Float64)
            return df.with_columns(
                (2 * np.pi * hour / 24).sin().alias("hour_sin"),
                (2 * np.pi * hour / 24).cos().alias("hour_cos"),
                pl.col(target_col).shift(24).alias("lag_24"),
            )

        df = _make_synthetic_df(500)
        fc = RidgeForecaster(quantity_name="target", max_horizon=10, feature_builder=my_builder)
        fc.fit(df)
        # Called at least once during fit
        assert len(calls) >= 1

    def test_custom_alphas(self) -> None:
        df = _make_synthetic_df(500)
        alphas = [1.0, 10.0]
        fc = RidgeForecaster(quantity_name="target", max_horizon=5, alphas=alphas)
        fc.fit(df)
        # Best alpha should be one of the provided values
        assert fc._models[0].alpha_ in alphas


class TestRidgeForecasterFitPredictCycle:
    """fit → predict cycle must work and return consistent output."""

    def test_multiple_fit_predict_cycles(self) -> None:
        """Each call to fit() should reset state and allow fresh predict()."""
        df = _make_synthetic_df(500)
        fc = RidgeForecaster(quantity_name="target", max_horizon=10)
        fc.fit(df)
        r1 = fc.predict(horizon=5)
        fc.fit(df)  # refit on the same data
        r2 = fc.predict(horizon=5)
        np.testing.assert_array_almost_equal(
            r1.forecast_df["target"].to_numpy(),
            r2.forecast_df["target"].to_numpy(),
        )
