from datetime import datetime, timedelta

import numpy as np
import polars as pl

from energy_trading.forecast.calibration import collect_rolling_origin_residuals
from energy_trading.forecast.models.statistical import SeasonalNaive
from energy_trading.forecast.scenarios import (
    ResidualBlockBootstrapScenarioGenerator,
    ScenarioGenerationConfig,
)


def _make_price_data(n_days: int = 10) -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    timestamps = [start + timedelta(hours=i) for i in range(n_days * 24)]
    daily_pattern = np.array([
        25,
        23,
        21,
        20,
        22,
        29,
        41,
        52,
        65,
        73,
        79,
        76,
        70,
        63,
        58,
        54,
        61,
        72,
        86,
        81,
        66,
        51,
        39,
        31,
    ])
    prices = []
    for hour in range(n_days * 24):
        day = hour // 24
        prices.append(float(daily_pattern[hour % 24] + 0.5 * day + (hour % 5)))
    return pl.DataFrame({"ds": timestamps, "price": prices})


def test_collect_rolling_origin_residuals_returns_out_of_sample_rows():
    data = _make_price_data()

    residuals = collect_rolling_origin_residuals(
        lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        data,
        initial_train_size=5 * 24,
        horizon=24,
        step_size=24,
        max_origins=3,
        quantity_name="price",
    )

    assert residuals.shape[0] == 3 * 24
    assert {
        "origin_ds",
        "target_ds",
        "horizon",
        "actual",
        "prediction",
        "residual",
        "model_name",
        "quantity_name",
        "origin_hour",
        "origin_dow",
        "target_hour",
        "target_dow",
        "month",
    }.issubset(residuals.columns)
    assert residuals["horizon"].min() == 1
    assert residuals["horizon"].max() == 24
    assert residuals["model_name"].unique().to_list() == ["SeasonalNaive(period=24)"]

    first_row = residuals.row(0, named=True)
    assert first_row["residual"] == first_row["actual"] - first_row["prediction"]


def test_residual_block_bootstrap_generates_reproducible_optimization_input():
    data = _make_price_data()
    residuals = collect_rolling_origin_residuals(
        lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        data,
        initial_train_size=5 * 24,
        horizon=24,
        step_size=24,
        quantity_name="price",
    )

    train_df = data.head(8 * 24)
    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)
    forecast = forecaster.predict(horizon=24)

    generator = ResidualBlockBootstrapScenarioGenerator()
    generator.fit(residuals)
    config = ScenarioGenerationConfig(n_scenarios=5, random_seed=7)

    first = generator.generate(forecast, config)
    second = generator.generate(forecast, config)

    assert first.n_scenarios == 5
    assert first.n_hours == 24
    assert first.quantity_name == "price"
    np.testing.assert_array_equal(first.trajectories[0].ds, forecast.forecast_df["ds"].to_numpy())
    for left, right in zip(first.trajectories, second.trajectories, strict=True):
        np.testing.assert_allclose(left.prices, right.prices)


def test_residual_block_bootstrap_can_center_residuals():
    data = _make_price_data()
    residuals = collect_rolling_origin_residuals(
        lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        data,
        initial_train_size=5 * 24,
        horizon=24,
        step_size=24,
        quantity_name="price",
    )
    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(data.head(8 * 24))
    forecast = forecaster.predict(horizon=24)

    generator = ResidualBlockBootstrapScenarioGenerator()
    generator.fit(residuals)

    raw = generator.generate(forecast, ScenarioGenerationConfig(n_scenarios=20, random_seed=11))
    centered = generator.generate(
        forecast,
        ScenarioGenerationConfig(n_scenarios=20, random_seed=11, center_residuals=True),
    )

    raw_mean = np.mean([trajectory.prices for trajectory in raw.trajectories], axis=0)
    centered_mean = np.mean([trajectory.prices for trajectory in centered.trajectories], axis=0)
    point = forecast.forecast_df["price"].to_numpy()

    assert np.mean(np.abs(centered_mean - point)) < np.mean(np.abs(raw_mean - point))
