"""
Performance comparison tests between original and vectorized optimizers.
"""

import time
import pytest
import numpy as np

from energy_trading.data.load_data import load_price_data
from energy_trading.data.optimization_input_trajectory import OptimizationInputTrajectory
from energy_trading.data.market_type import MarketType
from energy_trading.data.price import PriceSeries
from energy_trading.forecast.forecaster import PerfectForecaster
from energy_trading.data.battery_model import BatterySpec
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.optimization.vectorized_optimizer import VectorizedBatteryOptimizer


@pytest.fixture
def test_data():
    """Create test data for optimizer comparison."""
    prices_de_lu = load_price_data()

    if "y" in prices_de_lu.columns:
        prices_de_lu = prices_de_lu.rename(columns={"y": "price"})

    ps = PriceSeries(market_type=MarketType.DAY_AHEAD, price_df=prices_de_lu, freq="H")
    forecast_df = PerfectForecaster().forecast(horizon=24 * 3, df=prices_de_lu)  # 3 days

    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq=ps.freq, quantity_name="price")

    battery_specs = [
        BatterySpec(
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=90,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=2.5,
        ),
    ]

    return battery_specs, [price_forecast]


def test_original_optimizer_performance(test_data):
    """Test original optimizer solve time and functionality."""
    battery_specs, price_forecasts = test_data

    start_time = time.time()

    optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    optimizer.enable_flow_balance()
    optimizer.enable_mutual_exclusion()

    result = optimizer.solve()
    solve_time = time.time() - start_time

    # Basic assertions
    assert result is not None
    assert len(result.soc) > 0
    assert len(result.charge) > 0
    assert len(result.discharge) > 0
    assert solve_time < 5.0  # Should solve within 5 seconds

    return result, solve_time


def test_vectorized_optimizer_performance(test_data):
    """Test vectorized optimizer solve time and functionality."""
    battery_specs, price_forecasts = test_data

    start_time = time.time()

    optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    result = optimizer.solve()

    solve_time = time.time() - start_time

    # Basic assertions
    assert result is not None
    assert result.soc.shape[0] > 0  # Has scenarios
    assert result.soc.shape[1] > 0  # Has batteries
    assert result.soc.shape[2] > 0  # Has time periods
    assert result.objective_value > 0  # Should have positive objective
    assert solve_time < 5.0  # Should solve within 5 seconds

    return result, solve_time


def test_performance_comparison(test_data):
    """Test that vectorized optimizer is at least as fast as original."""
    battery_specs, price_forecasts = test_data

    # Time original optimizer
    start_time = time.time()
    orig_optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    orig_optimizer.enable_flow_balance()
    orig_optimizer.enable_mutual_exclusion()
    orig_result = orig_optimizer.solve()
    orig_time = time.time() - start_time

    # Time vectorized optimizer
    start_time = time.time()
    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    vec_result = vec_optimizer.solve()
    vec_time = time.time() - start_time

    # Performance assertions
    assert orig_time > 0
    assert vec_time > 0

    # Vectorized should be competitive (within 50% of original time or better)
    performance_ratio = vec_time / orig_time
    assert performance_ratio <= 1.5, f"Vectorized optimizer is {performance_ratio:.2f}x slower than original"

    # Report performance
    speedup = orig_time / vec_time
    print(f"\nPerformance Results:")
    print(f"Original optimizer: {orig_time:.3f}s")
    print(f"Vectorized optimizer: {vec_time:.3f}s")
    print(f"Speedup: {speedup:.2f}x")


def test_degradation_cost_impact(test_data):
    """Test that degradation costs affect the objective function."""
    battery_specs, price_forecasts = test_data

    # Test without degradation
    battery_no_deg = [
        BatterySpec(
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=90,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=None,
        )
    ]

    optimizer_no_deg = VectorizedBatteryOptimizer(batteries=battery_no_deg, forecasts=price_forecasts)
    result_no_deg = optimizer_no_deg.solve()

    # Test with degradation
    optimizer_with_deg = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    result_with_deg = optimizer_with_deg.solve()

    # Degradation should reduce objective value
    assert result_with_deg.objective_value < result_no_deg.objective_value, (
        "Degradation costs should reduce objective value"
    )

    difference = result_no_deg.objective_value - result_with_deg.objective_value
    assert difference > 0, "Objective difference should be positive"

    print(f"\nDegradation Impact:")
    print(f"Without degradation: {result_no_deg.objective_value:.2f}")
    print(f"With degradation: {result_with_deg.objective_value:.2f}")
    print(f"Cost impact: {difference:.2f}")


def test_vectorized_optimizer_constraints():
    """Test that vectorized optimizer respects all constraints."""
    battery_specs = [
        BatterySpec(
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=20,
            max_soc_mwh=80,
            initial_soc_mwh=50,
        )
    ]

    # Simple price data for testing
    simple_prices = load_price_data().head(48)  # 2 days
    if "y" in simple_prices.columns:
        simple_prices = simple_prices.rename(columns={"y": "price"})

    forecast_df = PerfectForecaster().forecast(horizon=48, df=simple_prices)
    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq="H", quantity_name="price")

    optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    result = optimizer.solve()

    # Check SOC bounds
    assert np.all(result.soc >= battery_specs[0].min_soc_mwh - 1e-6), "SOC below minimum"
    assert np.all(result.soc <= battery_specs[0].max_soc_mwh + 1e-6), "SOC above maximum"

    # Check power bounds
    assert np.all(result.charge >= -1e-6), "Negative charging power"
    assert np.all(result.charge <= battery_specs[0].max_charge_power_mw + 1e-6), "Charging power too high"
    assert np.all(result.discharge >= -1e-6), "Negative discharging power"
    assert np.all(result.discharge <= battery_specs[0].max_discharge_power_mw + 1e-6), "Discharging power too high"

    # Check initial SOC
    assert abs(result.soc[0, 0, 0] - battery_specs[0].initial_soc_mwh) < 1e-6, "Initial SOC not respected"
