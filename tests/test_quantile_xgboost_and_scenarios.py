"""Tests for Phase 4 (quantile XGBoost) and Phase 5 (quantile-to-scenario conversion)."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from energy_trading.evaluation.metrics import (
    mean_calibration_error,
    mean_pinball_loss,
    pinball_loss_by_horizon,
    quantile_calibration_by_horizon,
)
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoostMultiQuantile,
    _nearest_quantile_index,
)
from energy_trading.forecast.scenarios import (
    QuantileInterpolatedScenarioGenerator,
    ScenarioGenerationConfig,
    _build_rank_matrix,
    _extract_quantile_matrix,
    _invert_quantile_curve,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_price_data(n_days: int = 20) -> pl.DataFrame:
    """Synthetic hourly price series with daily seasonality."""
    start = datetime(2024, 1, 1)
    daily = np.array([25, 23, 21, 20, 22, 29, 41, 52, 65, 73, 79, 76, 70, 63, 58, 54, 61, 72, 86, 81, 66, 51, 39, 31], dtype=float)
    timestamps, prices = [], []
    for h in range(n_days * 24):
        timestamps.append(start + timedelta(hours=h))
        prices.append(daily[h % 24] + 0.3 * (h // 24) + float(h % 7))
    return pl.DataFrame({"ds": timestamps, "price": prices})


# ---------------------------------------------------------------------------
# Phase 4: MLForecastXGBoostMultiQuantile
# ---------------------------------------------------------------------------


class TestMLForecastXGBoostMultiQuantile:
    def _make_fitted_model(self, n_days: int = 18, horizon: int = 24) -> tuple:
        data = _make_price_data(n_days)
        train_df = data.head((n_days - 1) * 24)
        model = MLForecastXGBoostMultiQuantile(
            quantity_name="price",
            quantiles=(0.10, 0.50, 0.90),
            max_horizon=horizon,
            freq="1h",
            lags=list(range(1, 25)),
            xgb_params={"n_estimators": 5, "max_depth": 2, "n_jobs": 1},
            rolling_windows=[24],
        )
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(train_df)
        return model, train_df

    def test_model_name_encodes_quantiles(self):
        model = MLForecastXGBoostMultiQuantile(
            quantity_name="price",
            quantiles=(0.10, 0.50, 0.90),
            max_horizon=24,
            freq="1h",
        )
        assert "10" in model.model_name
        assert "50" in model.model_name
        assert "90" in model.model_name

    def test_predict_returns_quantile_columns(self):
        model, _ = self._make_fitted_model()
        result = model.predict(horizon=24)

        assert "price_q10" in result.forecast_df.columns
        assert "price_q50" in result.forecast_df.columns
        assert "price_q90" in result.forecast_df.columns
        assert "price" in result.forecast_df.columns
        assert len(result.forecast_df) == 24

    def test_monotonicity_enforced(self):
        """q10 <= q50 <= q90 for every timestamp after sort correction."""
        model, _ = self._make_fitted_model()
        result = model.predict(horizon=24)
        df = result.forecast_df

        q10 = df["price_q10"].to_numpy()
        q50 = df["price_q50"].to_numpy()
        q90 = df["price_q90"].to_numpy()

        assert np.all(q10 <= q50 + 1e-9), "q10 > q50 after monotonicity correction"
        assert np.all(q50 <= q90 + 1e-9), "q50 > q90 after monotonicity correction"

    def test_point_forecast_equals_q50(self):
        model, _ = self._make_fitted_model()
        result = model.predict(horizon=24)
        np.testing.assert_array_equal(
            result.forecast_df["price"].to_numpy(),
            result.forecast_df["price_q50"].to_numpy(),
        )

    def test_to_quantile_scenarios_works(self):
        model, _ = self._make_fitted_model()
        result = model.predict(horizon=24)
        opt = result.to_quantile_scenarios([0.10, 0.50, 0.90])
        assert opt.n_scenarios == 3
        assert opt.n_hours == 24

    def test_nearest_quantile_index(self):
        assert _nearest_quantile_index((0.05, 0.25, 0.50, 0.75, 0.95), 0.50) == 2
        assert _nearest_quantile_index((0.10, 0.50, 0.90), 0.50) == 1


# ---------------------------------------------------------------------------
# Phase 4: Pinball loss and calibration metrics
# ---------------------------------------------------------------------------


class TestPinballLossAndCalibration:
    def _make_test_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """actual (n_obs, horizon), quantile_forecasts (n_q, n_obs, horizon), quantiles."""
        rng = np.random.default_rng(0)
        n_obs, horizon = 10, 6
        actual = rng.normal(50, 10, (n_obs, horizon))
        quantiles = np.array([0.10, 0.50, 0.90])
        q_matrix = np.stack([
            actual - 15,  # q10: below actual
            actual,       # q50: at actual
            actual + 15,  # q90: above actual
        ])  # (3, n_obs, horizon)
        return actual, q_matrix, quantiles

    def test_pinball_loss_by_horizon_shape(self):
        actual, q_matrix, quantiles = self._make_test_data()
        result = pinball_loss_by_horizon(actual, q_matrix, quantiles)
        assert result.shape == (3, 6)

    def test_pinball_loss_non_negative(self):
        actual, q_matrix, quantiles = self._make_test_data()
        result = pinball_loss_by_horizon(actual, q_matrix, quantiles)
        assert np.all(result >= 0)

    def test_quantile_calibration_by_horizon_shape(self):
        actual, q_matrix, quantiles = self._make_test_data()
        result = quantile_calibration_by_horizon(actual, q_matrix, quantiles)
        assert result.shape == (3, 6)

    def test_calibration_q50_near_half_when_forecast_equals_actual(self):
        rng = np.random.default_rng(1)
        n_obs, horizon = 100, 4
        actual = rng.normal(50, 10, (n_obs, horizon))
        # q50 slightly above median → empirical coverage just above 0.5
        q50 = np.percentile(actual, 50, axis=0, keepdims=True).repeat(n_obs, axis=0)
        q_matrix = q50[None, :, :]  # (1, n_obs, horizon)
        quantiles = np.array([0.50])
        coverage = quantile_calibration_by_horizon(actual, q_matrix, quantiles)
        # Coverage at q50 should be ~0.5 across horizons
        assert np.all(np.abs(coverage[0] - 0.50) < 0.15)

    def test_mean_pinball_loss_scalar(self):
        actual, q_matrix, quantiles = self._make_test_data()
        result = mean_pinball_loss(actual, q_matrix, quantiles)
        assert isinstance(result, float)
        assert result >= 0

    def test_mean_calibration_error_scalar(self):
        actual, q_matrix, quantiles = self._make_test_data()
        result = mean_calibration_error(actual, q_matrix, quantiles)
        assert isinstance(result, float)
        assert 0 <= result <= 1

    def test_pinball_loss_input_validation(self):
        actual = np.ones((5, 6))
        q_matrix = np.ones((3, 5, 6))
        quantiles = np.array([0.1, 0.5, 0.9])
        # Wrong actual shape
        with pytest.raises(ValueError):
            pinball_loss_by_horizon(actual.ravel(), q_matrix, quantiles)
        # Wrong q_matrix shape
        with pytest.raises(ValueError):
            pinball_loss_by_horizon(actual, q_matrix.ravel().reshape(3, -1), quantiles)


# ---------------------------------------------------------------------------
# Phase 5: QuantileInterpolatedScenarioGenerator
# ---------------------------------------------------------------------------


def _make_forecast_result_with_quantiles(horizon: int = 12):
    """Build a ForecastResult that has quantile columns."""
    from energy_trading.forecast.models.base import ForecastResult

    start = datetime(2024, 3, 1)
    ds = [start + timedelta(hours=h) for h in range(horizon)]
    price = np.linspace(40, 80, horizon)
    q10 = price - 15
    q50 = price
    q90 = price + 15

    df = pl.DataFrame({
        "ds": ds,
        "price": price,
        "price_q10": q10,
        "price_q50": q50,
        "price_q90": q90,
    })
    return ForecastResult(forecast_df=df, quantity_name="price", freq="1h", model_name="TestQuantile")


class TestExtractQuantileMatrix:
    def test_returns_none_for_no_quantile_columns(self):
        from energy_trading.forecast.models.base import ForecastResult

        df = pl.DataFrame({"ds": [datetime(2024, 1, 1)], "price": [50.0]})
        result = ForecastResult(forecast_df=df, quantity_name="price", freq="1h", model_name="x")
        q, m = _extract_quantile_matrix(result)
        assert q is None and m is None

    def test_extracts_sorted_quantile_levels(self):
        forecast = _make_forecast_result_with_quantiles()
        quantiles, q_matrix = _extract_quantile_matrix(forecast)
        assert quantiles is not None
        np.testing.assert_array_almost_equal(quantiles, [0.10, 0.50, 0.90])
        assert q_matrix.shape == (3, 12)

    def test_monotonicity_respected(self):
        forecast = _make_forecast_result_with_quantiles()
        _, q_matrix = _extract_quantile_matrix(forecast)
        assert q_matrix is not None
        # q10 <= q50 <= q90 for every timestamp
        assert np.all(q_matrix[0] <= q_matrix[1] + 1e-9)
        assert np.all(q_matrix[1] <= q_matrix[2] + 1e-9)


class TestInvertQuantileCurve:
    def test_median_uniform_returns_q50(self):
        quantiles = np.array([0.10, 0.50, 0.90])
        q10, q50, q90 = 30.0, 50.0, 70.0
        q_matrix = np.array([[q10] * 4, [q50] * 4, [q90] * 4])  # (3, 4)
        uniform_matrix = np.full((10, 4), 0.50)
        prices = _invert_quantile_curve(quantiles, q_matrix, uniform_matrix)
        np.testing.assert_allclose(prices, q50, atol=1e-9)

    def test_lower_uniform_returns_near_q10(self):
        quantiles = np.array([0.10, 0.50, 0.90])
        q_matrix = np.array([[30.0], [50.0], [70.0]])  # (3, 1)
        uniform_matrix = np.array([[0.10]])  # (1, 1)
        prices = _invert_quantile_curve(quantiles, q_matrix, uniform_matrix)
        np.testing.assert_allclose(prices, [[30.0]], atol=1e-9)

    def test_output_shape(self):
        quantiles = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
        q_matrix = np.random.randn(5, 12)
        q_matrix = np.sort(q_matrix, axis=0)
        uniform_matrix = np.random.uniform(0, 1, (50, 12))
        prices = _invert_quantile_curve(quantiles, q_matrix, uniform_matrix)
        assert prices.shape == (50, 12)


class TestQuantileInterpolatedScenarioGenerator:
    def test_independent_uniform_generates_correct_shape(self):
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=False)
        gen.fit(pl.DataFrame())
        config = ScenarioGenerationConfig(n_scenarios=20, random_seed=1)
        opt = gen.generate(forecast, config)
        assert opt.n_scenarios == 20
        assert opt.n_hours == 12

    def test_independent_uniform_reproducible(self):
        forecast = _make_forecast_result_with_quantiles()
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=False)
        gen.fit(pl.DataFrame())
        config = ScenarioGenerationConfig(n_scenarios=10, random_seed=42)
        first = gen.generate(forecast, config)
        second = gen.generate(forecast, config)
        for t1, t2 in zip(first.trajectories, second.trajectories, strict=True):
            np.testing.assert_array_equal(t1.prices, t2.prices)

    def test_independent_uniform_stays_within_q_bounds(self):
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=False)
        gen.fit(pl.DataFrame())
        config = ScenarioGenerationConfig(n_scenarios=200, random_seed=7)
        opt = gen.generate(forecast, config)
        df = forecast.forecast_df
        q10 = df["price_q10"].to_numpy()
        q90 = df["price_q90"].to_numpy()
        for traj in opt.trajectories:
            assert np.all(traj.prices >= q10 - 1e-9)
            assert np.all(traj.prices <= q90 + 1e-9)

    def test_raises_without_quantile_columns(self):
        from energy_trading.forecast.models.base import ForecastResult

        df = pl.DataFrame({"ds": [datetime(2024, 1, 1)], "price": [50.0]})
        forecast = ForecastResult(forecast_df=df, quantity_name="price", freq="1h", model_name="x")
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=False)
        gen.fit(pl.DataFrame())
        with pytest.raises(ValueError, match="quantile columns"):
            gen.generate(forecast, ScenarioGenerationConfig(n_scenarios=5))


class TestBuildRankMatrix:
    def _make_calibration_df(self, n_origins: int = 5, horizon: int = 4) -> pl.DataFrame:
        rng = np.random.default_rng(0)
        rows = []
        base = datetime(2024, 1, 1)
        for o in range(n_origins):
            for h in range(1, horizon + 1):
                rows.append({
                    "origin_ds": base + timedelta(days=o),
                    "horizon": h,
                    "residual": float(rng.normal()),
                    "model_name": "test",
                })
        return pl.DataFrame(rows)

    def test_shape_matches_complete_origins(self):
        cal = self._make_calibration_df(n_origins=5, horizon=4)
        matrix = _build_rank_matrix(cal, horizon=4)
        assert matrix.shape == (5, 4)

    def test_rank_values_in_unit_interval(self):
        cal = self._make_calibration_df(n_origins=8, horizon=6)
        matrix = _build_rank_matrix(cal, horizon=6)
        assert np.all(matrix >= 0)
        assert np.all(matrix <= 1)

    def test_empty_calibration_returns_empty_matrix(self):
        matrix = _build_rank_matrix(pl.DataFrame(), horizon=4)
        assert matrix.shape == (0, 4)

    def test_incomplete_origins_excluded(self):
        # Only 3 of 5 origins have all 4 horizons
        rows = []
        base = datetime(2024, 1, 1)
        for o in range(3):
            for h in range(1, 5):
                rows.append({"origin_ds": base + timedelta(days=o), "horizon": h, "residual": float(o + h), "model_name": "x"})
        # Origin 3: only 2 horizons
        for h in range(1, 3):
            rows.append({"origin_ds": base + timedelta(days=3), "horizon": h, "residual": 0.0, "model_name": "x"})
        # Origin 4: all 4 horizons
        for h in range(1, 5):
            rows.append({"origin_ds": base + timedelta(days=4), "horizon": h, "residual": float(h), "model_name": "x"})

        cal = pl.DataFrame(rows)
        matrix = _build_rank_matrix(cal, horizon=4)
        assert matrix.shape == (4, 4)  # origins 0,1,2,4 complete; origin 3 excluded


class TestEmpiricalCopulaScenarioGenerator:
    def _make_calibration_df(self, n_origins: int = 10, horizon: int = 12) -> pl.DataFrame:
        rng = np.random.default_rng(99)
        rows = []
        base = datetime(2024, 1, 1)
        for o in range(n_origins):
            for h in range(1, horizon + 1):
                rows.append({
                    "origin_ds": base + timedelta(days=o),
                    "horizon": h,
                    "residual": float(rng.normal()),
                    "model_name": "TestQuantile",
                })
        return pl.DataFrame(rows)

    def test_generates_correct_shape(self):
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        cal = self._make_calibration_df(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=True)
        gen.fit(cal)
        config = ScenarioGenerationConfig(n_scenarios=15, random_seed=5, match_model_name=True)
        opt = gen.generate(forecast, config)
        assert opt.n_scenarios == 15
        assert opt.n_hours == 12

    def test_reproducible_with_same_seed(self):
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        cal = self._make_calibration_df(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=True)
        gen.fit(cal)
        config = ScenarioGenerationConfig(n_scenarios=10, random_seed=99, match_model_name=True)
        first = gen.generate(forecast, config)
        second = gen.generate(forecast, config)
        for t1, t2 in zip(first.trajectories, second.trajectories, strict=True):
            np.testing.assert_array_equal(t1.prices, t2.prices)

    def test_prices_within_quantile_bounds(self):
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        cal = self._make_calibration_df(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=True)
        gen.fit(cal)
        config = ScenarioGenerationConfig(n_scenarios=100, random_seed=3, match_model_name=False)
        opt = gen.generate(forecast, config)
        df = forecast.forecast_df
        q10 = df["price_q10"].to_numpy()
        q90 = df["price_q90"].to_numpy()
        for traj in opt.trajectories:
            assert np.all(traj.prices >= q10 - 1e-9)
            assert np.all(traj.prices <= q90 + 1e-9)

    def test_falls_back_to_independent_uniforms_when_no_calibration(self):
        """Copula mode falls back gracefully when calibration is empty."""
        forecast = _make_forecast_result_with_quantiles(horizon=12)
        gen = QuantileInterpolatedScenarioGenerator(use_empirical_copula=True)
        gen.fit(pl.DataFrame())
        config = ScenarioGenerationConfig(n_scenarios=5, random_seed=1)
        opt = gen.generate(forecast, config)
        assert opt.n_scenarios == 5
