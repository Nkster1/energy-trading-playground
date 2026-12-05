"""
Unit tests for SimpleBatterySimulator.

Tests verify:
1. Basic profitability with correlated forecasts
2. Loss with anti-correlated forecasts
3. Edge cases (empty arrays, single value)
4. Input format flexibility (list, numpy, polars)
"""

import pytest
import numpy as np
import polars as pl
from energy_trading.evaluation.simple_battery_simulator import (
    simulated_trading_pnl,
    SimpleBatterySimulator,
)


def test_profitable_strategy():
    """Test that good forecasts generate profit."""
    # Prices: low, high, medium, very_high
    y_true = [10.0, 50.0, 30.0, 60.0]
    y_pred = [15.0, 45.0, 35.0, 55.0]  # Correlates with actual

    pnl = simulated_trading_pnl(y_true, y_pred)

    # Charge 1 MWh at hour 0 (price 10), which stores sqrt(0.9) MWh; discharging it at
    # hour 3 delivers 0.9 MWh at price 60. PnL = 0.9 * 60 - 10 = 44
    assert pnl > 0, "Good forecast should generate profit"
    assert pnl == pytest.approx(44.0, abs=1e-6), f"Expected 44 EUR profit, got {pnl}"


def test_unprofitable_strategy():
    """Test that bad forecasts generate loss."""
    y_true = [10.0, 60.0, 10.0, 60.0]
    # Forecast is inverted: it calls hours 1 and 3 cheap and hours 0 and 2 expensive
    y_pred = [60.0, 10.0, 60.0, 10.0]

    pnl = simulated_trading_pnl(y_true, y_pred)

    # Hour 3 is after the last discharge hour, so only hour 1 charges: 1 MWh at 60.
    # Hour 2 discharges it, delivering 0.9 MWh at 10. PnL = 0.9 * 10 - 60 = -51
    assert pnl < 0, "Bad forecast should generate loss"
    assert pnl == pytest.approx(-51.0, abs=1e-6), f"Expected -51 EUR loss, got {pnl}"


def test_discharge_before_charge_is_not_possible():
    """Selling energy that has not been stored yet must not earn anything."""
    y_true = [200.0, 200.0, 200.0, 10.0, 10.0, 10.0]

    pnl = simulated_trading_pnl(y_true, y_true)

    # Expensive hours come first and the battery starts empty, so nothing can be sold,
    # and charging after the last discharge hour is skipped.
    assert pnl == pytest.approx(0.0, abs=1e-9)


def test_perfect_forecast():
    """Test that perfect forecast maximizes profit."""
    # Clear pattern: 2 low, 2 high
    y_true = [10.0, 20.0, 80.0, 90.0]
    y_pred = y_true  # Perfect forecast

    pnl = simulated_trading_pnl(y_true, y_pred)

    # The 33% thresholds select hour 0 to charge and hour 3 to discharge.
    # Charge 1 MWh at 10, deliver 0.9 MWh at 90. PnL = 0.9 * 90 - 10 = 71
    assert pnl > 0, "Perfect forecast should be profitable"
    assert pnl == pytest.approx(71.0, abs=1e-6)


def test_constant_prices():
    """Test that constant prices yield zero profit."""
    y_true = [50.0, 50.0, 50.0, 50.0]
    y_pred = [50.0, 50.0, 50.0, 50.0]

    pnl = simulated_trading_pnl(y_true, y_pred)

    # All hours have same price -> no arbitrage opportunity
    assert pnl == pytest.approx(0.0, abs=1e-6), "Constant prices should yield zero profit"


def test_input_formats():
    """Test that different input formats work correctly."""
    y_true_list = [10.0, 50.0, 30.0, 60.0]
    y_pred_list = [15.0, 45.0, 35.0, 55.0]

    # Test with lists
    pnl_list = simulated_trading_pnl(y_true_list, y_pred_list)

    # Test with numpy arrays
    pnl_numpy = simulated_trading_pnl(np.array(y_true_list), np.array(y_pred_list))

    # Test with polars Series
    pnl_polars = simulated_trading_pnl(pl.Series(y_true_list), pl.Series(y_pred_list))

    # All should give same result
    assert pnl_list == pytest.approx(pnl_numpy, abs=1e-6)
    assert pnl_list == pytest.approx(pnl_polars, abs=1e-6)


def test_battery_capacity_constraint():
    """Test that battery capacity limits are respected."""
    # Many low-price hours, few high-price hours
    y_true = [10.0, 10.0, 10.0, 100.0]
    y_pred = [10.0, 10.0, 10.0, 100.0]

    # With 1 MWh capacity, can only store 1 MWh total
    pnl = simulated_trading_pnl(y_true, y_pred, battery_capacity_mwh=1.0)

    # Each leg has efficiency sqrt(0.9). Filling 1 MWh of storage draws 1/sqrt(0.9) MWh
    # at price 10; emptying it delivers sqrt(0.9) MWh at price 100.
    # PnL = 100 * sqrt(0.9) - 10 / sqrt(0.9) ≈ 84.33
    expected_pnl = pytest.approx(100 * np.sqrt(0.9) - 10 / np.sqrt(0.9), abs=1e-6)
    assert pnl == expected_pnl


def test_battery_power_constraint():
    """Test that power rating limits are respected."""
    # Test with reduced power rating
    y_true = [10.0, 10.0, 100.0, 100.0]
    y_pred = [10.0, 10.0, 100.0, 100.0]

    # With 0.5 MW power, can only charge/discharge 0.5 MWh per hour
    pnl = simulated_trading_pnl(
        y_true,
        y_pred,
        battery_capacity_mwh=1.0,
        battery_power_mw=0.5,
    )

    # Draw 0.5 MWh at h0 and h1 (cost 10), storing sqrt(0.9) MWh. Discharge 0.5 MWh at h2
    # and the remaining 0.4 MWh at h3: 0.9 MWh delivered at 100. PnL = 90 - 10 = 80
    expected_pnl = 80.0
    assert pnl == pytest.approx(expected_pnl, abs=1e-6)


def test_empty_arrays():
    """Test handling of empty input arrays."""
    pnl = simulated_trading_pnl([], [])
    assert pnl == 0.0, "Empty arrays should yield zero PnL"


def test_single_value():
    """Test handling of single-value arrays."""
    pnl = simulated_trading_pnl([50.0], [50.0])
    # Can't arbitrage with single hour
    assert pnl == 0.0, "Single value should yield zero PnL"


def test_length_mismatch():
    """Test that length mismatch raises error."""
    with pytest.raises(ValueError, match="Length mismatch"):
        simulated_trading_pnl([10.0, 20.0], [10.0, 20.0, 30.0])


def test_class_interface():
    """Test object-oriented interface."""
    simulator = SimpleBatterySimulator(battery_capacity_mwh=2.0, battery_power_mw=1.0)

    y_true = [10.0, 50.0, 30.0, 60.0]
    y_pred = [15.0, 45.0, 35.0, 55.0]

    pnl = simulator.calculate_pnl(y_true, y_pred)

    # Should behave same as functional API
    pnl_functional = simulated_trading_pnl(y_true, y_pred, battery_capacity_mwh=2.0, battery_power_mw=1.0)

    assert pnl == pytest.approx(pnl_functional, abs=1e-6)


def test_realistic_day_ahead_scenario():
    """Test with realistic 24-hour day-ahead scenario."""
    # Typical day pattern: low at night, high at midday and evening
    y_true = [
        30.0,
        25.0,
        20.0,
        20.0,  # Night (0-3)
        25.0,
        35.0,
        45.0,
        50.0,  # Morning ramp (4-7)
        60.0,
        70.0,
        75.0,
        70.0,  # Midday peak (8-11)
        65.0,
        60.0,
        55.0,
        50.0,  # Afternoon (12-15)
        55.0,
        65.0,
        80.0,
        75.0,  # Evening peak (16-19)
        60.0,
        50.0,
        40.0,
        35.0,
    ]  # Night (20-23)

    # Good forecast (slightly noisy but correlated)
    rng = np.random.default_rng(0)
    y_pred = [p + rng.uniform(-3, 3) for p in y_true]

    pnl = simulated_trading_pnl(y_true, y_pred)

    # Should be profitable: charge at night (~20-30), discharge at
    # peaks (~70-80)
    assert pnl > 0, "Realistic scenario with good forecast should profit"

    # Default 2 MWh battery: fill overnight at ~20-30, sell into the midday peak at ~70-75.
    # The perfect-forecast PnL on this profile is about 80 EUR.
    assert pnl > 30, f"Expected significant profit (>30 EUR), got {pnl}"
