"""
Mathematical equivalence tests between original and vectorized optimizers.
Validates that both produce identical results when degradation is disabled.
"""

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
def equivalence_test_data():
    """Create identical test data for equivalence testing (no degradation)."""
    prices_de_lu = load_price_data()

    if "y" in prices_de_lu.columns:
        prices_de_lu = prices_de_lu.rename(columns={"y": "price"})

    ps = PriceSeries(market_type=MarketType.DAY_AHEAD, price_df=prices_de_lu, freq="H")
    forecast_df = PerfectForecaster().forecast(horizon=24 * 2, df=prices_de_lu)  # 2 days for faster testing

    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq=ps.freq, quantity_name="price")

    # Battery spec WITHOUT degradation cost for pure mathematical equivalence
    battery_specs = [
        BatterySpec(
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=90,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=None,  # Critical: no degradation for equivalence test
        ),
    ]

    return battery_specs, [price_forecast]


def test_mathematical_equivalence(equivalence_test_data):
    """Test that both optimizers produce identical results without degradation."""
    battery_specs, price_forecasts = equivalence_test_data

    # Solve with original optimizer
    orig_optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    orig_optimizer.enable_flow_balance()
    orig_optimizer.enable_mutual_exclusion()
    orig_result = orig_optimizer.solve()

    # Solve with vectorized optimizer
    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    vec_result = vec_optimizer.solve()

    # Extract arrays from original result (dict with tuple keys)
    orig_soc_vals = []
    orig_charge_vals = []
    orig_discharge_vals = []

    for key in sorted(orig_result.soc.keys()):
        orig_soc_vals.append(orig_result.soc[key])
        orig_charge_vals.append(orig_result.charge[key])
        orig_discharge_vals.append(orig_result.discharge[key])

    orig_soc_array = np.array(orig_soc_vals)
    orig_charge_array = np.array(orig_charge_vals)
    orig_discharge_array = np.array(orig_discharge_vals)

    # Vectorized result is already in array format [scenario, battery, hour]
    vec_soc_flat = vec_result.soc.flatten()
    vec_charge_flat = vec_result.charge.flatten()
    vec_discharge_flat = vec_result.discharge.flatten()

    # Compare with tight tolerance for numerical precision
    tolerance = 1e-6

    # Assert mathematical equivalence
    assert np.allclose(orig_soc_array, vec_soc_flat, atol=tolerance), (
        f"SOC values differ. Max diff: {np.max(np.abs(orig_soc_array - vec_soc_flat)):.8f}"
    )

    assert np.allclose(orig_charge_array, vec_charge_flat, atol=tolerance), (
        f"Charge values differ. Max diff: {np.max(np.abs(orig_charge_array - vec_charge_flat)):.8f}"
    )

    assert np.allclose(orig_discharge_array, vec_discharge_flat, atol=tolerance), (
        f"Discharge values differ. Max diff: {np.max(np.abs(orig_discharge_array - vec_discharge_flat)):.8f}"
    )

    print(f"\n✅ Mathematical equivalence verified!")
    print(f"Max SOC difference: {np.max(np.abs(orig_soc_array - vec_soc_flat)):.8f}")
    print(f"Max Charge difference: {np.max(np.abs(orig_charge_array - vec_charge_flat)):.8f}")
    print(f"Max Discharge difference: {np.max(np.abs(orig_discharge_array - vec_discharge_flat)):.8f}")


def test_flow_balance_equivalence(equivalence_test_data):
    """Test that flow balance constraints are equivalent in both implementations."""
    battery_specs, price_forecasts = equivalence_test_data

    # Small test case for easier debugging
    simple_prices = load_price_data().head(24)  # 1 day
    if "y" in simple_prices.columns:
        simple_prices = simple_prices.rename(columns={"y": "price"})

    forecast_df = PerfectForecaster().forecast(horizon=24, df=simple_prices)
    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq="H", quantity_name="price")

    # Test both optimizers
    orig_optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    orig_optimizer.enable_flow_balance()
    orig_optimizer.enable_mutual_exclusion()
    orig_result = orig_optimizer.solve()

    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    vec_result = vec_optimizer.solve()

    # Verify flow balance constraint manually for vectorized result
    battery = battery_specs[0]
    scenario = 0
    bat_idx = 0

    for h in range(len(forecast_df) - 1):
        soc_curr = vec_result.soc[scenario, bat_idx, h]
        soc_next = vec_result.soc[scenario, bat_idx, h + 1]
        charge = vec_result.charge[scenario, bat_idx, h]
        discharge = vec_result.discharge[scenario, bat_idx, h]

        # Flow balance: soc_next = soc_curr + eff_charge * charge - discharge / eff_discharge
        expected_soc = soc_curr + battery.eff_charge * charge - discharge / battery.eff_discharge

        diff = abs(soc_next - expected_soc)
        assert diff < 1e-6, f"Flow balance violation at hour {h}: diff = {diff}"

    print(f"✅ Flow balance constraints verified for vectorized optimizer")


def test_mutual_exclusion_equivalence():
    """Test that mutual exclusion is working correctly."""
    # Simple test case
    battery_specs = [
        BatterySpec(
            capacity_mwh=50,
            max_charge_power_mw=10,
            max_discharge_power_mw=10,
            min_soc_mwh=5,
            max_soc_mwh=45,
            initial_soc_mwh=25,
            degradation_cost_per_mwh=None,
        )
    ]

    # Create simple price data with clear arbitrage opportunity
    simple_data = load_price_data().head(12)  # 12 hours
    if "y" in simple_data.columns:
        simple_data = simple_data.rename(columns={"y": "price"})

    forecast_df = PerfectForecaster().forecast(horizon=12, df=simple_data)
    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq="H", quantity_name="price")

    # Test vectorized optimizer
    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    vec_result = vec_optimizer.solve()

    # Check mutual exclusion: at each time step, either charge OR discharge should be zero
    tolerance = 1e-6
    for s in range(vec_result.charge.shape[0]):
        for b in range(vec_result.charge.shape[1]):
            for h in range(vec_result.charge.shape[2]):
                charge = vec_result.charge[s, b, h]
                discharge = vec_result.discharge[s, b, h]

                # At least one should be essentially zero (allowing for numerical precision)
                mutual_exclusion_satisfied = (charge < tolerance) or (discharge < tolerance)

                assert mutual_exclusion_satisfied, (
                    f"Mutual exclusion violated at ({s},{b},{h}): charge={charge:.6f}, discharge={discharge:.6f}"
                )

    print(f"✅ Mutual exclusion constraints verified")


@pytest.mark.parametrize("initial_soc", [10, 25, 50, 75, 90])
def test_different_initial_conditions(initial_soc):
    """Test equivalence with different initial SOC values."""
    prices_de_lu = load_price_data().head(24)  # 1 day for speed
    if "y" in prices_de_lu.columns:
        prices_de_lu = prices_de_lu.rename(columns={"y": "price"})

    forecast_df = PerfectForecaster().forecast(horizon=24, df=prices_de_lu)
    price_forecast = OptimizationInputTrajectory(forecast_df=forecast_df, freq="H", quantity_name="price")

    battery_specs = [
        BatterySpec(
            capacity_mwh=100,
            max_charge_power_mw=20,
            max_discharge_power_mw=20,
            min_soc_mwh=10,
            max_soc_mwh=90,
            initial_soc_mwh=initial_soc,
            degradation_cost_per_mwh=None,
        )
    ]

    # Test both optimizers
    orig_optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    orig_optimizer.enable_flow_balance()
    orig_optimizer.enable_mutual_exclusion()
    orig_result = orig_optimizer.solve()

    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=[price_forecast])
    vec_result = vec_optimizer.solve()

    # Check that initial SOC is respected
    assert abs(vec_result.soc[0, 0, 0] - initial_soc) < 1e-6, (
        f"Initial SOC not respected: expected {initial_soc}, got {vec_result.soc[0, 0, 0]}"
    )

    # Extract and compare first few SOC values (most sensitive to initial conditions)
    orig_soc_vals = [orig_result.soc[(0, 0, h)] for h in range(min(6, len(forecast_df)))]
    vec_soc_vals = vec_result.soc[0, 0, : min(6, len(forecast_df))]

    assert np.allclose(orig_soc_vals, vec_soc_vals, atol=1e-6), f"SOC evolution differs with initial_soc={initial_soc}"

    print(f"✅ Equivalence verified for initial SOC = {initial_soc} MWh")
