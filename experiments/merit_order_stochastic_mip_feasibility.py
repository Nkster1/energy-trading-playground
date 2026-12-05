"""Feasibility experiment: Full-horizon non-anticipative stochastic dispatch.

Compares:
1. NonAnticipatativeStochasticOptimizer (stochastic, 5 scenarios)
2. BatteryOptimizer (deterministic, mean price)

Generates synthetic price scenarios with asymmetric fat-tailed shocks
to test whether the stochastic formulation differs from mean-price.

Saves all plots to experiments/results/stochastic_mip_feasibility/.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — required for CI / headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.optimization.nonanticipative_stochastic_optimizer import (
    NonAnticipatativeStochasticOptimizer,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "experiments/results/stochastic_mip_feasibility"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATTERY = BatterySpec(
    name="100MWh_battery",
    capacity_mwh=100.0,
    initial_soc_mwh=10.0,
    max_charge_power_mw=25.0,
    max_discharge_power_mw=25.0,
    eff_charge=0.95,
    eff_discharge=0.95,
    min_soc_mwh=10.0,
    max_soc_mwh=90.0,
)

N_HOURS = 38
N_SCENARIOS = 5
SEED = 42


# ---------------------------------------------------------------------------
# Scenario generation — asymmetric fat-tailed shocks
# ---------------------------------------------------------------------------
def generate_scenarios(n_scenarios: int = N_SCENARIOS, n_hours: int = N_HOURS, seed: int = SEED) -> np.ndarray:
    """Generate price scenarios: base trajectory with asymmetric fat-tailed shocks.

    The downside tail is fatter (larger negative excursions) to create the
    regime where stochastic optimisation could theoretically differ from
    mean-price deterministic (but won't for linear PnL — see analysis below).
    """
    rng = np.random.default_rng(seed)
    # Base: alternating cheap/expensive pattern typical of day-ahead prices
    hours = np.arange(n_hours)
    base = 40.0 + 30.0 * np.sin(2 * np.pi * hours / 24)  # EUR/MWh

    scenarios = np.zeros((n_scenarios, n_hours))
    for s in range(n_scenarios):
        # Asymmetric: downside ~ Gamma(2,15) → fat left tail when subtracted
        downside = rng.gamma(shape=2.0, scale=15.0, size=n_hours)
        upside = rng.gamma(shape=2.0, scale=8.0, size=n_hours)  # smaller upside
        # Each scenario draws from either upside or downside with p=0.4/0.6
        coin = rng.random(size=n_hours)
        shock = np.where(coin < 0.4, upside, -downside)
        scenarios[s] = np.clip(base + shock, -10.0, 300.0)

    return scenarios


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
def run_experiment():
    print("=" * 60)
    print("Full-Horizon Non-Anticipative Stochastic MIP Feasibility")
    print("=" * 60)

    price_scenarios = generate_scenarios()
    mean_prices = price_scenarios.mean(axis=0)

    print(f"\nScenario set: S={N_SCENARIOS}, H={N_HOURS}")
    print(f"Mean price range: [{mean_prices.min():.1f}, {mean_prices.max():.1f}] EUR/MWh")
    print(f"Price spread across scenarios: ±{price_scenarios.std(axis=0).mean():.1f} EUR/MWh (avg hourly std)")

    # --- Stochastic solve ---
    print("\n[1] NonAnticipatativeStochasticOptimizer...")
    stoch_opt = NonAnticipatativeStochasticOptimizer(battery_spec=BATTERY, n_scenarios=N_SCENARIOS)
    stoch_result = stoch_opt.optimize(price_scenarios)
    print(f"    Solve time: {stoch_result.solve_time*1000:.1f} ms")
    print(f"    Objective value: {stoch_result.objective_value:.2f} EUR")
    print(f"    Scenario PnL: {stoch_result.scenario_pnl}")
    print(f"    Mean scenario PnL: {stoch_result.scenario_pnl.mean():.2f} EUR")

    # --- Deterministic solve on mean prices ---
    print("\n[2] BatteryOptimizer (deterministic, mean prices)...")
    ds = pd.date_range("2025-01-01", periods=N_HOURS, freq="h").values.astype("datetime64[ns]")
    traj = PriceTrajectory(ds=ds, prices=mean_prices, freq="1h")
    opt_input = OptimizationInput(trajectories=[traj])
    det_result = BatteryOptimizer(batteries=[BATTERY], optimization_input=opt_input).solve()
    print(f"    Solve time: {det_result.solve_time*1000:.1f} ms")
    print(f"    Objective value: {det_result.objective_value:.2f} EUR")

    # Per-scenario PnL for deterministic schedule
    det_charge = det_result.charge[0, 0, :]
    det_discharge = det_result.discharge[0, 0, :]
    det_scenario_pnl = np.array([
        float(np.sum(price_scenarios[s] * (det_discharge - det_charge)))
        for s in range(N_SCENARIOS)
    ])
    print(f"    Scenario PnL: {det_scenario_pnl}")
    print(f"    Mean scenario PnL: {det_scenario_pnl.mean():.2f} EUR")

    # --- Equivalence check ---
    obj_diff = abs(stoch_result.objective_value - det_result.objective_value)
    schedule_charge_diff = np.max(np.abs(stoch_result.charge - det_charge))
    schedule_discharge_diff = np.max(np.abs(stoch_result.discharge - det_discharge))
    print(f"\n--- Equivalence Check ---")
    print(f"    Objective value difference: {obj_diff:.6f} EUR")
    print(f"    Max charge schedule diff:   {schedule_charge_diff:.6f} MW")
    print(f"    Max discharge schedule diff:{schedule_discharge_diff:.6f} MW")
    print(f"    Schedules match: {obj_diff < 0.01 and schedule_charge_diff < 0.01}")

    # ---------------------------------------------------------------------------
    # Plots
    # ---------------------------------------------------------------------------
    hours = np.arange(N_HOURS)

    # Plot 1: Scenario price paths
    fig, ax = plt.subplots(figsize=(12, 5))
    for s in range(N_SCENARIOS):
        ax.plot(hours, price_scenarios[s], alpha=0.5, linewidth=1.2, label=f"Scenario {s+1}")
    ax.plot(hours, mean_prices, color="black", linewidth=2.5, linestyle="--", label="Mean price")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title(f"Synthetic Price Scenarios (S={N_SCENARIOS}, H={N_HOURS})\nAsymmetric fat-tailed downside shocks")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_price_scenarios.png", dpi=150)
    plt.close(fig)
    print("\nSaved: 01_price_scenarios.png")

    # Plot 2: Stochastic vs deterministic dispatch (charge/discharge bars)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1 = axes[0]
    width = 0.4
    ax1.bar(hours - width/2, stoch_result.charge, width=width, color="steelblue", alpha=0.8, label="Stochastic charge")
    ax1.bar(hours - width/2, -stoch_result.discharge, width=width, color="tomato", alpha=0.8, label="Stochastic discharge")
    ax1.bar(hours + width/2, det_charge, width=width, color="cornflowerblue", alpha=0.5, label="Det. (mean) charge")
    ax1.bar(hours + width/2, -det_discharge, width=width, color="lightsalmon", alpha=0.5, label="Det. (mean) discharge")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_ylabel("Power (MW)")
    ax1.set_title("Dispatch Comparison: Stochastic vs Deterministic (Mean-Price)\n"
                  "Full non-anticipativity → single shared schedule → collapses to mean-price for linear PnL")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3, axis="y")

    ax2 = axes[1]
    ax2.plot(hours, stoch_result.soc, color="steelblue", linewidth=2, marker="o", markersize=3, label="Stochastic SOC")
    ax2.plot(hours, det_result.soc[0, 0, :], color="darkorange", linewidth=2, linestyle="--",
             marker="s", markersize=3, label="Deterministic SOC")
    ax2.axhline(BATTERY.min_soc_mwh, color="red", linestyle=":", linewidth=1, alpha=0.7, label=f"SOC min={BATTERY.min_soc_mwh}")
    ax2.axhline(BATTERY.max_soc_mwh, color="green", linestyle=":", linewidth=1, alpha=0.7, label=f"SOC max={BATTERY.max_soc_mwh}")
    ax2.set_xlabel("Hour")
    ax2.set_ylabel("SOC (MWh)")
    ax2.set_title("SOC Trajectories: Stochastic vs Deterministic")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_dispatch_and_soc_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved: 02_dispatch_and_soc_comparison.png")

    # Plot 3: Per-scenario PnL comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(N_SCENARIOS)
    width = 0.35
    bars1 = ax.bar(x - width/2, stoch_result.scenario_pnl, width=width,
                   color="steelblue", alpha=0.85, label="Stochastic schedule")
    bars2 = ax.bar(x + width/2, det_scenario_pnl, width=width,
                   color="darkorange", alpha=0.85, label="Deterministic schedule (mean prices)")

    ax.axhline(stoch_result.scenario_pnl.mean(), color="steelblue", linestyle="--", linewidth=1.5,
               label=f"Stochastic mean PnL: {stoch_result.scenario_pnl.mean():.0f} EUR")
    ax.axhline(det_scenario_pnl.mean(), color="darkorange", linestyle="--", linewidth=1.5,
               label=f"Deterministic mean PnL: {det_scenario_pnl.mean():.0f} EUR")

    ax.set_xlabel("Scenario")
    ax.set_ylabel("Realized PnL (EUR)")
    ax.set_title("Realized PnL per Scenario: Stochastic vs Deterministic Schedule\n"
                 "(Evaluated on actual scenario prices, not forecast/mean prices)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{s+1}" for s in range(N_SCENARIOS)])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_per_scenario_pnl.png", dpi=150)
    plt.close(fig)
    print("Saved: 03_per_scenario_pnl.png")

    # Plot 4: Objective vs schedule differences (equivalence diagnostic)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax_l = axes[0]
    ax_l.bar(["Stochastic\nobjective", "Deterministic\n(mean-price) obj"],
             [stoch_result.objective_value, det_result.objective_value],
             color=["steelblue", "darkorange"], alpha=0.85, edgecolor="black")
    ax_l.set_ylabel("Objective value (EUR)")
    ax_l.set_title(f"Objective Values\nDiff: {obj_diff:.4f} EUR")
    ax_l.grid(True, alpha=0.3, axis="y")

    ax_r = axes[1]
    ax_r.plot(hours, np.abs(stoch_result.charge - det_charge), color="steelblue", label="Charge diff (abs)")
    ax_r.plot(hours, np.abs(stoch_result.discharge - det_discharge), color="darkorange", label="Discharge diff (abs)")
    ax_r.set_xlabel("Hour")
    ax_r.set_ylabel("Schedule difference (MW)")
    ax_r.set_title(f"Schedule Differences per Hour\nMax charge: {schedule_charge_diff:.4f}, Max discharge: {schedule_discharge_diff:.4f}")
    ax_r.legend(fontsize=8)
    ax_r.grid(True, alpha=0.3)

    fig.suptitle("Mean-Price Equivalence Diagnostic\n"
                 "Full non-anticipativity collapses to mean-price for linear objectives", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_equivalence_diagnostic.png", dpi=150)
    plt.close(fig)
    print("Saved: 04_equivalence_diagnostic.png")

    # ---------------------------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summary = {
        "Stochastic objective (EUR)": stoch_result.objective_value,
        "Deterministic obj (EUR)": det_result.objective_value,
        "Obj difference (EUR)": obj_diff,
        "Stochastic mean scenario PnL (EUR)": stoch_result.scenario_pnl.mean(),
        "Deterministic mean scenario PnL (EUR)": det_scenario_pnl.mean(),
        "Stochastic solve time (ms)": stoch_result.solve_time * 1000,
        "Deterministic solve time (ms)": det_result.solve_time * 1000,
        "Schedules identical": bool(obj_diff < 0.01 and schedule_charge_diff < 0.01),
    }
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return summary


if __name__ == "__main__":
    run_experiment()
