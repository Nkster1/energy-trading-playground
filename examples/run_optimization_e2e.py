"""
End-to-end battery optimization pipeline script.

This script demonstrates the complete workflow:
1. Load price data
2. Create forecasts
3. Define battery specifications
4. Run optimization with both algorithms
5. Compare results and generate visualizations
6. Analyze model behavior and performance
"""

import time
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt

from energy_trading.data.load_data import load_price_data
from energy_trading.data.forecast_output import ForecastOutput
from energy_trading.data.market_type import MarketType
from energy_trading.data.price import PriceSeries
from energy_trading.forecast.forecaster import PerfectForecaster
from energy_trading.data.battery_model import BatterySpec
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.optimization.vectorized_optimizer import VectorizedBatteryOptimizer


def setup_optimization_problem(horizon_days=7, battery_config="default"):
    """
    Set up the optimization problem with data and battery specifications.

    Args:
        horizon_days: Number of days to optimize (default: 7)
        battery_config: Battery configuration preset ("default", "large", "fast")

    Returns:
        tuple: (battery_specs, price_forecasts, setup_info)
    """
    print(f"🔄 Loading price data...")
    start_time = time.time()

    # Load price data
    prices_de_lu = load_price_data()

    # Convert to format expected by optimization
    if "y" in prices_de_lu.columns:
        prices_de_lu = prices_de_lu.rename(columns={"y": "price"})

    ps = PriceSeries(market_type=MarketType.DAY_AHEAD, price_df=prices_de_lu, freq="H")

    # Create forecast for specified horizon
    horizon_hours = horizon_days * 24
    forecast_df = PerfectForecaster().forecast(horizon=horizon_hours, df=prices_de_lu)

    price_forecast = ForecastOutput(forecast_df=forecast_df, freq=ps.freq, quantity_name="price")

    load_time = time.time() - start_time

    # Define battery configurations
    battery_configs = {
        "default": BatterySpec(
            name="Standard_Battery_4h",
            capacity_mwh=100,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=5,
            max_soc_mwh=95,
            initial_soc_mwh=50,
            degradation_cost_per_mwh=2.5,
            eff_charge=0.95,
            eff_discharge=0.95,
        ),
        "large": BatterySpec(
            name="Large_Battery_8h",
            capacity_mwh=200,
            max_charge_power_mw=25,
            max_discharge_power_mw=25,
            min_soc_mwh=10,
            max_soc_mwh=190,
            initial_soc_mwh=100,
            degradation_cost_per_mwh=3.0,
            eff_charge=0.93,
            eff_discharge=0.93,
        ),
        "fast": BatterySpec(
            name="Fast_Battery_2h",
            capacity_mwh=50,
            max_charge_power_mw=50,
            max_discharge_power_mw=50,
            min_soc_mwh=2,
            max_soc_mwh=48,
            initial_soc_mwh=25,
            degradation_cost_per_mwh=4.0,
            eff_charge=0.90,
            eff_discharge=0.90,
        ),
    }

    battery_specs = [battery_configs[battery_config]]
    price_forecasts = [price_forecast]

    # Calculate price statistics
    price_stats = {
        "mean_price": forecast_df["price"].mean(),
        "min_price": forecast_df["price"].min(),
        "max_price": forecast_df["price"].max(),
        "price_volatility": forecast_df["price"].std(),
        "daily_spread": forecast_df.groupby(forecast_df.index // 24)["price"].apply(lambda x: x.max() - x.min()).mean(),
    }

    setup_info = {
        "horizon_days": horizon_days,
        "horizon_hours": horizon_hours,
        "battery_config": battery_config,
        "load_time": load_time,
        "price_stats": price_stats,
        "data_period": f"{forecast_df['ds'].iloc[0]} to {forecast_df['ds'].iloc[-1]}",
    }

    print(f"✅ Data loaded in {load_time:.2f}s")
    print(f"📊 Optimization horizon: {horizon_days} days ({horizon_hours} hours)")
    print(f"🔋 Battery config: {battery_config} ({battery_specs[0].name})")
    print(f"💰 Price range: €{price_stats['min_price']:.2f} - €{price_stats['max_price']:.2f}/MWh")
    print(f"📈 Average daily spread: €{price_stats['daily_spread']:.2f}/MWh")

    return battery_specs, price_forecasts, setup_info


def run_optimization_comparison(battery_specs, price_forecasts):
    """
    Run both optimization algorithms and compare results.

    Args:
        battery_specs: List of battery specifications
        price_forecasts: List of price forecasts

    Returns:
        dict: Results from both optimizers with timing info
    """
    print(f"\n🚀 Running optimization comparison...")

    results = {}

    # Run original optimizer
    print("⚙️  Running original optimizer...")
    start_time = time.time()

    orig_optimizer = BatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    orig_optimizer.enable_flow_balance()
    orig_optimizer.enable_mutual_exclusion()
    orig_optimizer.enable_cycle_limit()

    orig_result = orig_optimizer.solve()
    orig_time = time.time() - start_time

    results["original"] = {"result": orig_result, "solve_time": orig_time, "name": "Original (Dict-based)"}

    # Run vectorized optimizer
    print("⚙️  Running vectorized optimizer...")
    start_time = time.time()

    vec_optimizer = VectorizedBatteryOptimizer(batteries=battery_specs, forecasts=price_forecasts)
    vec_result = vec_optimizer.solve()
    vec_time = time.time() - start_time

    results["vectorized"] = {
        "result": vec_result,
        "solve_time": vec_time,
        "name": "Vectorized (Array-based)",
        "objective_value": vec_result.objective_value,
    }

    # Performance comparison
    speedup = orig_time / vec_time
    print(f"⏱️  Original optimizer: {orig_time:.3f}s")
    print(f"⏱️  Vectorized optimizer: {vec_time:.3f}s")
    print(f"🚀 Speedup: {speedup:.2f}x")
    print(f"💰 Objective value: €{vec_result.objective_value:.2f}")

    return results


def analyze_results(results, battery_specs, price_forecasts, setup_info):
    """
    Analyze optimization results and extract key insights.

    Args:
        results: Results from both optimizers
        battery_specs: Battery specifications
        price_forecasts: Price forecasts
        setup_info: Setup information

    Returns:
        dict: Analysis summary
    """
    print(f"\n📊 Analyzing optimization results...")

    vec_result = results["vectorized"]["result"]
    forecast = price_forecasts[0]
    battery = battery_specs[0]

    # Extract data for analysis (using vectorized results)
    scenario = 0
    bat_idx = 0

    soc_values = vec_result.soc[scenario, bat_idx, :]
    charge_values = vec_result.charge[scenario, bat_idx, :]
    discharge_values = vec_result.discharge[scenario, bat_idx, :]
    prices = forecast.forecast_df["price"].values

    # Calculate key metrics
    total_charge_energy = charge_values.sum()
    total_discharge_energy = discharge_values.sum()
    round_trip_efficiency = total_discharge_energy / total_charge_energy if total_charge_energy > 0 else 0

    # Calculate revenue components
    revenue_from_discharge = (discharge_values * prices).sum()
    cost_of_charge = (charge_values * prices).sum()
    gross_revenue = revenue_from_discharge - cost_of_charge

    # Calculate degradation costs
    degradation_cost = 0
    if battery.degradation_cost_per_mwh:
        total_cycled = total_charge_energy + total_discharge_energy
        degradation_cost = total_cycled * battery.degradation_cost_per_mwh

    net_revenue = gross_revenue - degradation_cost

    # Utilization metrics
    avg_soc = soc_values.mean()
    soc_utilization = (soc_values.max() - soc_values.min()) / battery.capacity_mwh
    power_utilization = max(
        charge_values.max() / battery.max_charge_power_mw, discharge_values.max() / battery.max_discharge_power_mw
    )

    # Cycle analysis
    cycles = total_discharge_energy / battery.capacity_mwh

    analysis = {
        "energy": {
            "total_charge_mwh": total_charge_energy,
            "total_discharge_mwh": total_discharge_energy,
            "round_trip_efficiency": round_trip_efficiency,
            "equivalent_cycles": cycles,
        },
        "financial": {
            "gross_revenue_eur": gross_revenue,
            "degradation_cost_eur": degradation_cost,
            "net_revenue_eur": net_revenue,
            "revenue_per_mwh": net_revenue / battery.capacity_mwh if battery.capacity_mwh > 0 else 0,
        },
        "utilization": {
            "avg_soc_mwh": avg_soc,
            "soc_utilization_pct": soc_utilization * 100,
            "power_utilization_pct": power_utilization * 100,
        },
        "performance": {
            "objective_value": vec_result.objective_value,
            "solve_time": results["vectorized"]["solve_time"],
        },
    }

    # Print summary
    print(f"🔋 Energy Performance:")
    print(f"   • Total charged: {total_charge_energy:.1f} MWh")
    print(f"   • Total discharged: {total_discharge_energy:.1f} MWh")
    print(f"   • Round-trip efficiency: {round_trip_efficiency * 100:.1f}%")
    print(f"   • Equivalent full cycles: {cycles:.2f}")

    print(f"💰 Financial Performance:")
    print(f"   • Gross revenue: €{gross_revenue:.2f}")
    print(f"   • Degradation cost: €{degradation_cost:.2f}")
    print(f"   • Net revenue: €{net_revenue:.2f}")
    print(f"   • Revenue per MWh capacity: €{net_revenue / battery.capacity_mwh:.2f}")

    print(f"📈 Utilization:")
    print(f"   • Average SOC: {avg_soc:.1f} MWh ({avg_soc / battery.capacity_mwh * 100:.1f}%)")
    print(f"   • SOC range utilized: {soc_utilization * 100:.1f}%")
    print(f"   • Peak power utilization: {power_utilization * 100:.1f}%")

    return analysis


def main():
    """Run the complete end-to-end optimization pipeline."""
    print("🔋 Battery Energy Storage Optimization - End-to-End Analysis")
    print("=" * 60)

    start_time = time.time()

    try:
        # Step 1: Setup optimization problem
        battery_specs, price_forecasts, setup_info = setup_optimization_problem(
            horizon_days=5,  # Optimize for 5 days
            battery_config="default",
        )

        # Step 2: Run optimization comparison
        results = run_optimization_comparison(battery_specs, price_forecasts)

        # Step 3: Analyze results
        analysis = analyze_results(results, battery_specs, price_forecasts, setup_info)

        # Step 4: Summary
        total_time = time.time() - start_time
        print(f"\n✅ End-to-end analysis completed in {total_time:.2f}s")

        return {
            "setup_info": setup_info,
            "results": results,
            "analysis": analysis,
            "battery_specs": battery_specs,
            "price_forecasts": price_forecasts,
        }

    except Exception as e:
        print(f"❌ Error during optimization: {e}")
        raise


if __name__ == "__main__":
    pipeline_results = main()

    print(f"\n🎯 Ready for visualization!")
    print(f"   • Use pipeline_results for plotting and further analysis")
    print(f"   • Results available for both optimizers")
    print(f"   • Run with different battery_config: 'default', 'large', 'fast'")
