"""
End-to-end test for Iteration 1 baseline functionality.

This test validates the complete workflow:
1. Create mock price data with realistic patterns
2. Train SeasonalNaive forecaster
3. Generate forecast
4. Convert to OptimizationInputTrajectory
5. Calculate PnL using SimpleBatterySimulator

Success Criteria:
- All components integrate without errors
- PnL calculation completes
- Results are economically interpretable
"""

import polars as pl
import pytest
from datetime import datetime, timedelta
import numpy as np


from energy_trading.forecast.models.statistical import SeasonalNaive
from energy_trading.evaluation.simple_battery_simulator import (
    simulated_trading_pnl,
)


@pytest.fixture
def mock_price_data():
    """
    Create realistic mock electricity price data.

    Pattern: Daily seasonality with:
    - Low prices at night (20-30 EUR/MWh)
    - High prices at midday and evening peaks (60-80 EUR/MWh)
    - Some random variation

    Returns:
        tuple: (train_df, test_df) with 7 days each
    """
    import numpy as np

    np.random.seed(42)

    # Create 14 days of hourly data
    start_date = datetime(2024, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(14 * 24)]

    # Base daily pattern (24 hours)
    base_pattern = [
        25.0,
        22.0,
        20.0,
        20.0,  # Night (0-3)
        22.0,
        28.0,
        40.0,
        50.0,  # Morning ramp (4-7)
        65.0,
        75.0,
        80.0,
        75.0,  # Midday peak (8-11)
        70.0,
        65.0,
        60.0,
        55.0,  # Afternoon (12-15)
        60.0,
        70.0,
        85.0,
        80.0,  # Evening peak (16-19)
        65.0,
        50.0,
        40.0,
        30.0,  # Night decline (20-23)
    ]

    # Repeat pattern for 14 days with some noise
    prices = []
    for day in range(14):
        for hour_price in base_pattern:
            # Add some random noise (±5 EUR/MWh)
            noise = np.random.normal(0, 3)
            price = max(10.0, hour_price + noise)  # Floor at 10 EUR/MWh
            prices.append(price)

    # Create dataframe
    df = pl.DataFrame({"ds": timestamps, "price": prices})

    # Split: first 7 days = train, last 7 days = test
    train_df = df.head(7 * 24)
    test_df = df.tail(7 * 24)

    return train_df, test_df


def test_seasonal_naive_trains_on_mock_data(mock_price_data):
    """Test that SeasonalNaive can train on mock data."""
    train_df, _ = mock_price_data

    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")

    # Should train without errors
    forecaster.fit(train_df)
    result = forecaster.predict(horizon=48)

    assert len(result.forecast_df) == 48
    assert forecaster._is_fitted
    assert forecaster._last_values is not None
    assert len(forecaster._last_values) == 24


def test_seasonal_naive_predicts_valid_forecast(mock_price_data):
    """Test that SeasonalNaive generates valid forecasts."""
    train_df, _ = mock_price_data

    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)

    # Generate 24-hour forecast
    result = forecaster.predict(horizon=24)

    # Validate forecast structure
    assert result.forecast_df.shape[0] == 24
    assert "ds" in result.forecast_df.columns
    assert "price" in result.forecast_df.columns
    assert result.quantity_name == "price"
    assert result.model_name == "SeasonalNaive(period=24)"

    # Validate forecast values are reasonable
    forecast_prices = result.get_point_forecast()
    assert len(forecast_prices) == 24
    assert all(forecast_prices > 0)  # Prices should be positive
    assert all(forecast_prices < 200)  # Prices should be reasonable (< 200 EUR/MWh)


def test_forecast_converts_to_optimization_input(mock_price_data):
    """Test conversion to OptimizationInputTrajectory."""
    train_df, _ = mock_price_data

    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)
    result = forecaster.predict(horizon=24)

    # Convert to optimization input
    opt_input = result.to_optimization_input()

    # Validate structure
    assert opt_input.quantity_name == "price"
    assert opt_input.freq == "1h"
    assert opt_input.forecast_df.shape[0] == 24
    assert "ds" in opt_input.forecast_df.columns
    assert "price" in opt_input.forecast_df.columns


def test_pnl_calculation_end_to_end(mock_price_data):
    """
    Test end-to-end PnL calculation.

    This is the PRIMARY SUCCESS METRIC for Iteration 1.
    """
    train_df, test_df = mock_price_data

    # Train forecaster
    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)

    # Generate forecast for first day of test set
    result = forecaster.predict(horizon=24)
    y_pred = result.get_point_forecast()

    # Get actual prices from test set (first 24 hours)
    y_true = test_df.head(24)["price"]

    # Calculate PnL
    pnl = simulated_trading_pnl(
        y_true=y_true,
        y_pred=y_pred,
        battery_capacity_mwh=1.0,
        battery_power_mw=1.0,
    )

    # Validate PnL is calculated
    assert isinstance(pnl, float)
    assert not pl.Series([pnl]).is_null()[0]  # Not NaN

    # PnL should be positive for good seasonal forecast
    # (our mock data has clear daily patterns)
    assert pnl > 0, f"Expected positive PnL, got {pnl:.2f} EUR"

    # PnL should be in reasonable range
    # (between 0 and +100 EUR for 1 MWh battery over 24h)
    assert 0 < pnl < 100, f"PnL {pnl:.2f} EUR is outside expected range"

    print(f"\n✓ Iteration 1 SUCCESS: SeasonalNaive PnL = {pnl:.2f} EUR")


def test_multiple_day_forecast(mock_price_data):
    """Test that forecaster can predict multiple days ahead."""
    train_df, _ = mock_price_data

    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)

    # Forecast 3 days (72 hours)
    result = forecaster.predict(horizon=72)

    assert result.forecast_df.shape[0] == 72
    assert len(result.get_point_forecast()) == 72

    # First 24 hours should match last 24 hours of training
    forecast_day1 = result.get_point_forecast().head(24).to_list()
    last_train_day = train_df.tail(24)["price"].to_list()

    assert forecast_day1 == last_train_day


def test_benchmark_against_perfect_forecast(mock_price_data):
    """
    Benchmark: How much PnL vs. perfect forecast?

    This establishes an upper bound on achievable PnL.
    """
    train_df, test_df = mock_price_data

    # Get actual prices for next 24 hours
    y_true = test_df.head(24)["price"]

    # Perfect forecast (oracle)
    pnl_perfect = simulated_trading_pnl(
        y_true=y_true,
        y_pred=y_true,  # Perfect forecast
        battery_capacity_mwh=1.0,
        battery_power_mw=1.0,
    )

    # Seasonal Naive forecast
    forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
    forecaster.fit(train_df)
    result = forecaster.predict(horizon=24)
    y_pred = result.get_point_forecast()

    pnl_forecast = simulated_trading_pnl(
        y_true=y_true,
        y_pred=y_pred,
        battery_capacity_mwh=1.0,
        battery_power_mw=1.0,
    )

    # Calculate efficiency: how much of perfect PnL did we capture?
    if pnl_perfect > 0:
        efficiency = (pnl_forecast / pnl_perfect) * 100
    else:
        efficiency = 0.0

    print(f"\n📊 Benchmark Results:")
    print(f"  Perfect Forecast PnL: {pnl_perfect:.2f} EUR")
    print(f"  Seasonal Naive PnL:   {pnl_forecast:.2f} EUR")
    print(f"  Efficiency:           {efficiency:.1f}%")

    # Seasonal Naive should capture significant value on our mock data
    # (since it has perfect daily seasonality)
    assert efficiency > 50, f"Expected >50% efficiency on seasonal data, got {efficiency:.1f}%"


def test_walk_forward_simulation(mock_price_data):
    """
    Test multi-day walk-forward simulation.

    Simulates daily re-forecasting over 7 days.
    """
    train_df, test_df = mock_price_data

    total_pnl = 0.0
    daily_pnls = []

    # Simulate 7 days of trading
    for day in range(7):
        # Train on all data up to this point
        train_end = len(train_df) + (day * 24)
        current_train = pl.concat([train_df, test_df.head(day * 24)])

        # Train forecaster
        forecaster = SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h")
        forecaster.fit(current_train)

        # Forecast next 24 hours
        result = forecaster.predict(horizon=24)
        y_pred = result.get_point_forecast()

        # Get actual prices
        y_true = test_df.slice(day * 24, 24)["price"]

        # Calculate daily PnL
        daily_pnl = simulated_trading_pnl(
            y_true=y_true,
            y_pred=y_pred,
            battery_capacity_mwh=1.0,
            battery_power_mw=1.0,
        )

        daily_pnls.append(daily_pnl)
        total_pnl += daily_pnl

    avg_daily_pnl = total_pnl / 7

    print(f"\n📈 Walk-Forward Simulation (7 days):")
    print(f"  Total PnL:        {total_pnl:.2f} EUR")
    print(f"  Avg Daily PnL:    {avg_daily_pnl:.2f} EUR")
    print(f"  Daily PnLs:       {[f'{p:.1f}' for p in daily_pnls]}")

    # Should be profitable overall
    assert total_pnl > 0, f"Expected positive total PnL, got {total_pnl:.2f}"
    assert avg_daily_pnl > 0, f"Expected positive avg daily PnL, got {avg_daily_pnl:.2f}"


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v", "-s"])
