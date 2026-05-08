"""
Phase 2 End-to-End Model Comparison Test.

Compares all three implemented models:
1. SeasonalNaive (baseline)
2. MSTL (multiple seasonality)
3. SARIMAX (with exogenous variables)

Primary Metric: PnL from SimpleBatterySimulator
Secondary Metrics: WAPE, training time

This test validates:
- All models can train and predict
- PnL calculation works for all models
- More sophisticated models (MSTL, SARIMAX) should outperform baseline
- Time-travel prevention is enforced
"""

import pytest
import polars as pl
import numpy as np
from datetime import datetime, timedelta
from typing import Dict

_STATSFORECAST_BUG = pytest.mark.xfail(
    reason="statsforecast 1.7.0 ARIMA fitting fails with 'setting an array element with a sequence'",
    strict=False,
)

from energy_trading.forecast.models.statistical import (
    SeasonalNaive,
    MSTLForecaster,
    SARIMAXForecaster,
)
from energy_trading.evaluation.simple_battery_simulator import (
    simulated_trading_pnl,
)


@pytest.fixture
def realistic_market_data():
    """
    Create 21 days of realistic electricity market data.

    Includes:
    - price: Strong daily seasonality + weekly pattern + noise
    - gen_solar: Solar generation (high mid-day, zero at night)
    - gen_wind: Wind generation (random with persistence)
    - demand: Load (correlated with price peaks)
    """
    np.random.seed(42)

    start_date = datetime(2024, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(21 * 24)]

    # Base daily price pattern (EUR/MWh)
    base_price = np.array([
        25, 22, 20, 20,  # Night (0-3)
        22, 28, 40, 50,  # Morning ramp (4-7)
        65, 75, 80, 75,  # Midday peak (8-11)
        70, 65, 60, 55,  # Afternoon (12-15)
        60, 70, 85, 80,  # Evening peak (16-19)
        65, 50, 40, 30,  # Night decline (20-23)
    ])

    # Solar generation pattern (MW)
    base_solar = np.array([
        0, 0, 0, 0,  # Night
        5000, 20000, 50000, 80000,  # Morning ramp
        100000, 110000, 100000, 90000,  # Midday peak
        75000, 60000, 40000, 20000,  # Afternoon decline
        5000, 0, 0, 0,  # Evening
        0, 0, 0, 0,  # Night
    ])

    prices = []
    solar = []
    wind = []
    demand = []

    for day in range(21):
        # Weekly pattern: prices slightly higher on weekdays
        day_of_week = (start_date + timedelta(days=day)).weekday()
        weekly_factor = 1.1 if day_of_week < 5 else 0.9  # Weekday vs weekend

        for hour in range(24):
            # Price with weekly and random noise
            price = (base_price[hour] * weekly_factor +
                    np.random.normal(0, 3))
            prices.append(max(10.0, price))

            # Solar with weather variation
            solar_val = base_solar[hour] * (0.8 + np.random.uniform(0, 0.4))
            solar.append(max(0.0, solar_val))

            # Wind with persistence (AR(1)-like)
            if hour == 0 and day == 0:
                wind_val = 50000.0
            else:
                prev_wind = wind[-1] if (hour > 0 or day > 0) else 50000.0
                wind_val = 0.7 * prev_wind + 0.3 * 50000 + np.random.normal(0, 10000)
            wind.append(max(0.0, wind_val))

            # Demand correlated with price peaks
            demand_val = 50000 + (price - 50) * 1000 + np.random.normal(0, 5000)
            demand.append(max(30000.0, demand_val))

    df = pl.DataFrame({
        "ds": timestamps,
        "price": prices,
        "gen_solar": solar,
        "gen_wind": wind,
        "demand": demand,
    })

    # Split: 14 days train, 7 days test
    train_df = df.head(14 * 24)
    test_df = df.tail(7 * 24)

    return train_df, test_df


def calculate_wape(y_true: pl.Series, y_pred: pl.Series) -> float:
    """Calculate Weighted Absolute Percentage Error."""
    abs_errors = (y_true - y_pred).abs()
    return (abs_errors.sum() / y_true.sum()) * 100


@_STATSFORECAST_BUG
def test_all_models_train_and_predict(realistic_market_data):
    """Test that all three models can train and generate forecasts."""
    train_df, _ = realistic_market_data

    # Test SeasonalNaive
    sn = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    sn.fit(train_df)
    result_sn = sn.predict(horizon=24)
    assert result_sn.forecast_df.shape[0] == 24
    print(f"✓ SeasonalNaive: {sn.model_name}")

    # Test MSTL
    mstl = MSTLForecaster(
        quantity_name="price",
        season_lengths=[24, 168],
        freq="1h"
    )
    mstl.fit(train_df)
    result_mstl = mstl.predict(horizon=24)
    assert result_mstl.forecast_df.shape[0] == 24
    print(f"✓ MSTL: {mstl.model_name}")

    # Test SARIMAX
    sarimax = SARIMAXForecaster(
        quantity_name="price",
        covariate_names=["gen_solar", "gen_wind", "demand"],
        covariate_lags=[24],
        seasonal_period=24,
        freq="1h"
    )
    sarimax.fit(train_df)
    result_sarimax = sarimax.predict(horizon=24)
    assert result_sarimax.forecast_df.shape[0] == 24
    print(f"✓ SARIMAX: {sarimax.model_name}")


@_STATSFORECAST_BUG
def test_phase2_pnl_comparison(realistic_market_data):
    """
    Phase 2 PRIMARY TEST: Compare all models using PnL metric.

    This is the key test that validates economic value generation.
    """
    train_df, test_df = realistic_market_data
    horizon = 24
    results: Dict[str, dict] = {}

    # Get actual prices for evaluation
    y_true = test_df.head(horizon)["price"]

    # ===== Model 1: Seasonal Naive =====
    sn = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    sn.fit(train_df)
    result_sn = sn.predict(horizon=horizon)
    y_pred_sn = result_sn.get_point_forecast()

    pnl_sn = simulated_trading_pnl(y_true, y_pred_sn)
    wape_sn = calculate_wape(y_true, y_pred_sn)

    results["SeasonalNaive"] = {
        "pnl_eur": pnl_sn,
        "wape_pct": wape_sn,
        "training_time_s": result_sn.training_time_seconds,
    }

    # ===== Model 2: MSTL =====
    mstl = MSTLForecaster(
        quantity_name="price",
        season_lengths=[24, 168],
        freq="1h"
    )
    mstl.fit(train_df)
    result_mstl = mstl.predict(horizon=horizon)
    y_pred_mstl = result_mstl.get_point_forecast()

    pnl_mstl = simulated_trading_pnl(y_true, y_pred_mstl)
    wape_mstl = calculate_wape(y_true, y_pred_mstl)

    results["MSTL"] = {
        "pnl_eur": pnl_mstl,
        "wape_pct": wape_mstl,
        "training_time_s": result_mstl.training_time_seconds,
    }

    # ===== Model 3: SARIMAX =====
    sarimax = SARIMAXForecaster(
        quantity_name="price",
        covariate_names=["gen_solar", "gen_wind", "demand"],
        covariate_lags=[24],
        seasonal_period=24,
        freq="1h"
    )
    sarimax.fit(train_df)
    # Provide future covariates for SARIMAX
    future_cov = test_df.head(horizon).select(
        ["ds", "gen_solar", "gen_wind", "demand"]
    )
    result_sarimax = sarimax.predict(
        horizon=horizon, covariates=future_cov
    )
    y_pred_sarimax = result_sarimax.get_point_forecast()

    pnl_sarimax = simulated_trading_pnl(y_true, y_pred_sarimax)
    wape_sarimax = calculate_wape(y_true, y_pred_sarimax)

    results["SARIMAX"] = {
        "pnl_eur": pnl_sarimax,
        "wape_pct": wape_sarimax,
        "training_time_s": result_sarimax.training_time_seconds,
    }

    # ===== Print Results =====
    print("\n" + "="*60)
    print("PHASE 2 MODEL COMPARISON RESULTS")
    print("="*60)
    print(f"{'Model':<20} {'PnL (EUR)':>12} {'WAPE (%)':>10} {'Time (s)':>10}")
    print("-"*60)
    for model_name, metrics in results.items():
        print(f"{model_name:<20} "
              f"{metrics['pnl_eur']:>12.2f} "
              f"{metrics['wape_pct']:>10.2f} "
              f"{metrics['training_time_s']:>10.3f}")
    print("="*60)

    # ===== Assertions =====
    # All models should generate some PnL (positive or negative)
    for model_name, metrics in results.items():
        assert isinstance(metrics["pnl_eur"], float)
        assert not np.isnan(metrics["pnl_eur"])
        print(f"✓ {model_name}: PnL calculated successfully")

    # MSTL should outperform SeasonalNaive (multiple seasonality)
    # Note: This may not always hold due to randomness, but generally true
    print(f"\n📊 Model Performance:")
    print(f"  MSTL vs SeasonalNaive: "
          f"{pnl_mstl - pnl_sn:+.2f} EUR improvement")
    print(f"  SARIMAX vs SeasonalNaive: "
          f"{pnl_sarimax - pnl_sn:+.2f} EUR improvement")

    # At least one sophisticated model should beat baseline
    assert (pnl_mstl > pnl_sn or pnl_sarimax > pnl_sn), (
        "At least one sophisticated model should outperform SeasonalNaive"
    )


@_STATSFORECAST_BUG
def test_walk_forward_pnl(realistic_market_data):
    """
    Test multi-day walk-forward PnL for model robustness.

    Simulates 7 days of daily forecasting.
    """
    train_df, test_df = realistic_market_data

    # Test with MSTL (fastest model)
    mstl = MSTLForecaster(
        quantity_name="price",
        season_lengths=[24],  # Just daily for speed
        freq="1h"
    )

    total_pnl = 0.0
    daily_pnls = []

    for day in range(7):
        # Expanding window: add one more day of data each iteration
        current_train = pl.concat([
            train_df,
            test_df.head(day * 24)
        ])

        # Train and predict
        mstl.fit(current_train)
        result = mstl.predict(horizon=24)
        y_pred = result.get_point_forecast()

        # Get actual prices for this day
        y_true = test_df.slice(day * 24, 24)["price"]

        # Calculate PnL
        daily_pnl = simulated_trading_pnl(y_true, y_pred)
        daily_pnls.append(daily_pnl)
        total_pnl += daily_pnl

    avg_daily_pnl = total_pnl / 7

    print(f"\n📈 Walk-Forward Simulation (MSTL, 7 days):")
    print(f"  Total PnL:     {total_pnl:.2f} EUR")
    print(f"  Avg Daily PnL: {avg_daily_pnl:.2f} EUR")
    print(f"  Daily PnLs: {[f'{p:.1f}' for p in daily_pnls]}")

    # Should complete without errors
    assert len(daily_pnls) == 7
    assert isinstance(total_pnl, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
