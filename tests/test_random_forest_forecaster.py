"""Tests for RandomForestForecaster (IForecaster implementation)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.models.linear.random_forest_forecaster import RandomForestForecaster

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_df(n_hours: int = 500, quantity_name: str = "target") -> pl.DataFrame:
    """Create a synthetic hourly time series with ds + target columns."""
    start = dt.datetime(2023, 1, 1, tzinfo=dt.UTC)
    rng = np.random.default_rng(42)
    hours = np.arange(n_hours)
    values = (
        0.5 * np.sin(2 * np.pi * hours / 24)
        + 0.3 * np.sin(2 * np.pi * hours / (24 * 7))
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


class TestRandomForestForecasterInterface:
    """RandomForestForecaster must satisfy the IForecaster protocol."""

    def test_isinstance_iforecaster(self) -> None:
        fc = RandomForestForecaster(quantity_name="target")
        assert isinstance(fc, IForecaster)

    def test_model_name_is_string(self) -> None:
        fc = RandomForestForecaster(quantity_name="price")
        assert isinstance(fc.model_name, str)
        assert len(fc.model_name) > 0

    def test_model_name_override(self) -> None:
        fc = RandomForestForecaster(quantity_name="price", model_name_override="MyRF")
        assert fc.model_name == "MyRF"

    def test_model_name_contains_n_estimators(self) -> None:
        fc = RandomForestForecaster(quantity_name="target", n_estimators=50)
        assert "50" in fc.model_name


class TestRandomForestForecasterFit:
    """fit() must succeed without error on valid data."""

    def test_fit_no_error(self) -> None:
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=10, n_estimators=10)
        fc.fit(df)  # should not raise

    def test_fit_sets_fitted_flag(self) -> None:
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=5, n_estimators=5)
        assert not fc._is_fitted
        fc.fit(df)
        assert fc._is_fitted

    def test_fit_produces_one_model_per_horizon(self) -> None:
        df = _make_synthetic_df(500)
        horizon = 12
        fc = RandomForestForecaster(quantity_name="target", max_horizon=horizon, n_estimators=5)
        fc.fit(df)
        assert len(fc._models) == horizon

    def test_predict_raises_before_fit(self) -> None:
        fc = RandomForestForecaster(quantity_name="target", max_horizon=10)
        with pytest.raises(ValueError, match=r"fit\(\)"):
            fc.predict(horizon=5)

    def test_fit_no_scaler(self) -> None:
        """RF needs no scaler — _scalers attribute must not exist or be empty."""
        df = _make_synthetic_df(400)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=5, n_estimators=5)
        fc.fit(df)
        # RandomForestForecaster should not have _scalers (unlike RidgeForecaster)
        assert not hasattr(fc, "_scalers") or not fc._scalers  # type: ignore[attr-defined]


class TestRandomForestForecasterPredict:
    """predict() must return a correctly-shaped ForecastResult."""

    @pytest.fixture
    def fitted_forecaster(self) -> RandomForestForecaster:
        df = _make_synthetic_df(600)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=38, n_estimators=10)
        fc.fit(df)
        return fc

    def test_predict_returns_forecast_result(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        assert isinstance(result, ForecastResult)

    def test_predict_output_shape(self, fitted_forecaster: RandomForestForecaster) -> None:
        horizon = 24
        result = fitted_forecaster.predict(horizon=horizon)
        assert len(result.forecast_df) == horizon

    def test_predict_columns(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=10)
        assert "ds" in result.forecast_df.columns
        assert "target" in result.forecast_df.columns

    def test_predict_quantity_name(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=5)
        assert result.quantity_name == "target"

    def test_predict_horizon_38(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=38)
        assert len(result.forecast_df) == 38

    def test_predict_raises_beyond_max_horizon(self, fitted_forecaster: RandomForestForecaster) -> None:
        with pytest.raises(ValueError, match="max_horizon"):
            fitted_forecaster.predict(horizon=100)

    def test_predict_values_finite(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        vals = result.forecast_df["target"].to_numpy()
        assert np.isfinite(vals).all(), "Predictions must be finite"

    def test_predict_ds_monotonic(self, fitted_forecaster: RandomForestForecaster) -> None:
        result = fitted_forecaster.predict(horizon=24)
        ds = result.forecast_df["ds"].to_list()
        diffs = [(ds[i + 1] - ds[i]).total_seconds() for i in range(len(ds) - 1)]
        assert all(d == 3600.0 for d in diffs), "Future timestamps must be 1h apart"


class TestRandomForestForecasterCustomFeatureBuilder:
    """Custom feature_builder is used when injected."""

    def test_custom_feature_builder_called(self) -> None:
        calls: list[int] = []

        def my_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
            calls.append(1)
            hour = pl.col("ds").dt.hour().cast(pl.Float64)
            return df.with_columns(
                (2 * np.pi * hour / 24).sin().alias("hour_sin"),
                (2 * np.pi * hour / 24).cos().alias("hour_cos"),
                pl.col(target_col).shift(24).alias("lag_24"),
            )

        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(
            quantity_name="target", max_horizon=5, feature_builder=my_builder, n_estimators=5
        )
        fc.fit(df)
        assert len(calls) >= 1

    def test_n_estimators_parameter(self) -> None:
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=5, n_estimators=7)
        fc.fit(df)
        assert fc._models[0].n_estimators == 7

    def test_max_depth_parameter(self) -> None:
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=5, n_estimators=5, max_depth=3)
        fc.fit(df)
        assert fc._models[0].max_depth == 3

    def test_tree_regularisation_parameters(self) -> None:
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(
            quantity_name="target",
            max_horizon=5,
            n_estimators=5,
            min_samples_leaf=4,
            max_features=0.75,
            max_samples=0.8,
        )
        fc.fit(df)
        assert fc._models[0].min_samples_leaf == 4
        assert fc._models[0].max_features == 0.75
        assert fc._models[0].max_samples == 0.8


class TestRandomForestForecasterFitPredictCycle:
    """fit → predict cycle must work and return consistent output."""

    def test_multiple_fit_predict_cycles(self) -> None:
        """Each call to fit() should reset state and allow fresh predict()."""
        df = _make_synthetic_df(500)
        fc = RandomForestForecaster(quantity_name="target", max_horizon=5, n_estimators=5, random_state=0)
        fc.fit(df)
        r1 = fc.predict(horizon=5)
        fc.fit(df)  # refit on the same data
        r2 = fc.predict(horizon=5)
        np.testing.assert_array_almost_equal(
            r1.forecast_df["target"].to_numpy(),
            r2.forecast_df["target"].to_numpy(),
        )
