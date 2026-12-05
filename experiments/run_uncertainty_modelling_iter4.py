"""Experiment: uncertainty_modelling iteration 4 — MIP dispatch vs greedy.

Compare four dispatch strategies under the canonical evaluation protocol:

1. Greedy point forecast (MSE XGBoost) — replicate locked baseline ~90.14%
2. MIP p50 (BatteryOptimizer on q50 trajectory from MLForecastXGBoostMultiQuantile)
3. MIP deterministic point forecast (BatteryOptimizer on MSE point forecast)
4. MIP stochastic 3-scenario (q10/q50/q90 as 3 scenarios, average schedule executed)

Hypothesis: MIP dispatch on q50 beats greedy point-forecast because MIP optimally
allocates charge/discharge within the battery constraints instead of using a
fixed-percentile greedy heuristic.

The stochastic 3-scenario MIP tests whether scenario averaging adds robustness.

Canonical evaluation parameters:
- n_estimators=300, horizon=38h, 10-fold, forecast_hour=10, test_frequency_days=19
- greedy: simulated_trading_pnl (percentiles=0.33)
- mip: BatteryOptimizer + mip_pnl (actual prices)
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import contextlib
import io
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning, module="statsforecast.*")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "examples"))

from walk_forward_common import load_market_data, _XGB_LAGS
from energy_trading.evaluation.pnl import greedy_pnl as _greedy_pnl, mip_pnl
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostMultiQuantile,
)
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "uncertainty_modelling_iter4"

# Canonical evaluation parameters matching locked baseline
N_ESTIMATORS = 300
HORIZON = 38
TRAIN_DAYS = 365
FORECAST_HOUR = 10
N_TEST_PERIODS = 10
TEST_FREQUENCY_DAYS = 19

# Battery spec matching greedy simulator (capacity=2MWh, power=1MW, RTE=0.90)
# BatterySpec uses separate charge/discharge efficiencies; sqrt(0.90) ≈ 0.9487
_RTE_EFF = 0.9487  # so eff_charge * eff_discharge ≈ 0.90

BATTERY = BatterySpec(
    name="canonical",
    capacity_mwh=2.0,
    initial_soc_mwh=0.0,
    max_charge_power_mw=1.0,
    max_discharge_power_mw=1.0,
    eff_charge=_RTE_EFF,
    eff_discharge=_RTE_EFF,
    min_soc_mwh=0.0,
    max_soc_mwh=2.0,
    degradation_cost_per_mwh=None,
    max_cycles_per_day=None,
)

GREEDY_PERCENTILES = 0.33
BATTERY_CAPACITY_MWH = 2.0
BATTERY_POWER_MW = 1.0
ROUND_TRIP_EFFICIENCY = 0.90

LOCKED_BASELINE_PNL = 2764.56
LOCKED_BASELINE_CAPTURE = 85.76
LOCKED_BASELINE_PERFECT = 3210.39

_XGB_FULL_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 3,
    "learning_rate": 0.05,
    "n_estimators": N_ESTIMATORS,
    "min_child_weight": 5,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
}

_XGB_QUANTILE_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "n_estimators": N_ESTIMATORS,
    "min_child_weight": 5,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
}


def greedy_pnl_legacy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Standard greedy PnL using legacy simulated_trading_pnl."""
    return simulated_trading_pnl(
        actual,
        predicted,
        battery_capacity_mwh=BATTERY_CAPACITY_MWH,
        battery_power_mw=BATTERY_POWER_MW,
        percentiles=GREEDY_PERCENTILES,
        round_trip_efficiency=ROUND_TRIP_EFFICIENCY,
    )


def run_mip(
    actual_prices: np.ndarray,
    opt_input: OptimizationInput,
    label: str,
) -> float:
    """Run BatteryOptimizer on the given OptimizationInput and reprice at actual prices.

    For multi-scenario inputs, the average dispatch schedule is executed.
    Returns realized PnL in EUR.
    """
    optimizer = BatteryOptimizer(batteries=[BATTERY], optimization_input=opt_input)
    result = optimizer.solve()

    # result.charge/discharge: shape (n_scenarios, n_batteries, n_hours)
    n_scenarios = result.charge.shape[0]

    # Average schedule across scenarios (ensemble dispatch)
    avg_charge = result.charge.mean(axis=0)[0]   # (n_hours,)
    avg_discharge = result.discharge.mean(axis=0)[0]  # (n_hours,)

    pnl = mip_pnl(
        actual_prices=actual_prices,
        charge=avg_charge,
        discharge=avg_discharge,
        degradation_cost_per_mwh=0.0,
    )
    return pnl, n_scenarios, result.solve_time


def prices_to_single_scenario(actual: np.ndarray, forecast_prices: np.ndarray, freq: str = "1h") -> OptimizationInput:
    """Wrap a price array in an OptimizationInput with a single scenario."""
    base = np.datetime64("2020-01-01T00:00", "ns")
    ds = np.array([base + np.timedelta64(i, "h") for i in range(len(forecast_prices))], dtype="datetime64[ns]")
    trajectory = PriceTrajectory(ds=ds, prices=forecast_prices.astype(np.float64), freq=freq)
    return OptimizationInput(trajectories=[trajectory], quantity_name="price")


def find_fold_starts(data: pl.DataFrame) -> list:
    min_training_size = TRAIN_DAYS * 24
    all_timestamps = data["ds"].to_list()
    ts_to_idx = {ts: i for i, ts in enumerate(all_timestamps)}

    candidates = [
        ts for ts in all_timestamps
        if ts.hour == FORECAST_HOUR
        and min_training_size <= ts_to_idx[ts] < len(all_timestamps) - HORIZON
    ]

    test_timestamps: list = []
    last_ts = None
    for ts in reversed(candidates):
        if last_ts is None or (last_ts - ts).total_seconds() / 86400 >= TEST_FREQUENCY_DAYS:
            test_timestamps.append(ts)
            last_ts = ts
        if len(test_timestamps) >= N_TEST_PERIODS:
            break

    return sorted(test_timestamps)


def run_backtest(data: pl.DataFrame) -> pd.DataFrame:
    fold_starts = find_fold_starts(data)

    print(f"Running {len(fold_starts)} folds, n_estimators={N_ESTIMATORS}, horizon={HORIZON}h")
    print("Fold dates:")
    for i, ts in enumerate(fold_starts, start=1):
        print(f"  Fold {i}: {ts}")
    print()

    fold_rows: list[dict] = []

    for fold_id, test_ts in enumerate(fold_starts, start=1):
        train_df = data.filter(pl.col("ds") < test_ts)
        if len(train_df) > TRAIN_DAYS * 24:
            train_df = train_df.tail(TRAIN_DAYS * 24)

        actual_df = data.filter(pl.col("ds") >= test_ts).head(HORIZON)
        actual = actual_df["price"].to_numpy()

        print(f"\nFold {fold_id}: {test_ts} (train rows: {len(train_df)})")

        # ---- Strategy 1: Greedy point forecast (MSE XGBoost — replicates locked baseline) ----
        try:
            point_model = MLForecastXGBoost(
                quantity_name="price",
                max_horizon=HORIZON,
                freq="1h",
                lags=_XGB_LAGS,
                rolling_windows=[24, 168],
                xgb_params=dict(_XGB_FULL_PARAMS),
                model_name_override="XGB-point(MSE,n=300)",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                point_model.fit(train_df)
            point_result = point_model.predict(horizon=HORIZON)
            y_point = point_result.get_point_forecast().to_numpy()

            pnl_greedy_point = greedy_pnl_legacy(actual, y_point)
            fold_rows.append({
                "fold_id": fold_id, "fold_start": test_ts,
                "model_key": "greedy_point",
                "model_name": "Greedy-XGB-MSE",
                "status": "ok",
                "pnl_eur": pnl_greedy_point,
                "solve_time_s": None,
            })
            print(f"  [1] Greedy point:    PnL={pnl_greedy_point:,.2f} EUR")

            # ---- Strategy 2: MIP on point forecast (deterministic MIP) ----
            try:
                opt_input_point = prices_to_single_scenario(actual, y_point)
                pnl_mip_point, _, st = run_mip(actual, opt_input_point, "mip-point")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_point",
                    "model_name": "MIP-XGB-MSE",
                    "status": "ok",
                    "pnl_eur": pnl_mip_point,
                    "solve_time_s": st,
                })
                print(f"  [2] MIP point:       PnL={pnl_mip_point:,.2f} EUR (solve={st:.1f}s)")
            except Exception as exc:
                print(f"  [2] MIP point FAILED: {exc}")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_point",
                    "model_name": "MIP-XGB-MSE",
                    "status": "failed",
                    "pnl_eur": np.nan,
                    "solve_time_s": None,
                })

        except Exception as exc:
            print(f"  [1] Point forecast FAILED: {exc}")
            for key, name in [("greedy_point", "Greedy-XGB-MSE"), ("mip_point", "MIP-XGB-MSE")]:
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": key, "model_name": name,
                    "status": "failed", "pnl_eur": np.nan, "solve_time_s": None,
                })

        # ---- Strategies 3 & 4: Multi-quantile model (q10/q50/q90) ----
        try:
            quantile_model = MLForecastXGBoostMultiQuantile(
                quantity_name="price",
                quantiles=(0.10, 0.50, 0.90),
                max_horizon=HORIZON,
                freq="1h",
                lags=_XGB_LAGS,
                xgb_params=dict(_XGB_QUANTILE_PARAMS),
                rolling_windows=[24, 168],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                quantile_model.fit(train_df)
            quantile_result = quantile_model.predict(horizon=HORIZON)

            y_q50 = quantile_result.forecast_df["price_q50"].to_numpy()

            # Strategy 3: MIP on q50 (single deterministic MIP using median quantile forecast)
            try:
                opt_input_q50 = prices_to_single_scenario(actual, y_q50)
                pnl_mip_q50, _, st = run_mip(actual, opt_input_q50, "mip-q50")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_q50",
                    "model_name": "MIP-XGB-q50",
                    "status": "ok",
                    "pnl_eur": pnl_mip_q50,
                    "solve_time_s": st,
                })
                print(f"  [3] MIP q50:         PnL={pnl_mip_q50:,.2f} EUR (solve={st:.1f}s)")
            except Exception as exc:
                print(f"  [3] MIP q50 FAILED: {exc}")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_q50",
                    "model_name": "MIP-XGB-q50",
                    "status": "failed",
                    "pnl_eur": np.nan,
                    "solve_time_s": None,
                })

            # Strategy 4: Stochastic MIP — 3 quantile scenarios (q10/q50/q90)
            # BatteryOptimizer optimizes average profit across 3 price scenarios.
            # Each scenario gets its own independent dispatch schedule; we execute the average.
            try:
                opt_input_3s = quantile_result.to_quantile_scenarios([0.10, 0.50, 0.90])
                pnl_mip_3s, n_sc, st = run_mip(actual, opt_input_3s, "mip-3scenarios")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_3scenarios",
                    "model_name": f"MIP-stochastic-3s(q10/q50/q90)",
                    "status": "ok",
                    "pnl_eur": pnl_mip_3s,
                    "solve_time_s": st,
                })
                print(f"  [4] MIP 3-scenario:  PnL={pnl_mip_3s:,.2f} EUR (solve={st:.1f}s)")
            except Exception as exc:
                print(f"  [4] MIP 3-scenario FAILED: {exc}")
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": "mip_3scenarios",
                    "model_name": "MIP-stochastic-3s(q10/q50/q90)",
                    "status": "failed",
                    "pnl_eur": np.nan,
                    "solve_time_s": None,
                })

        except Exception as exc:
            import traceback
            print(f"  [3,4] Multi-quantile FAILED: {exc}")
            traceback.print_exc()
            for key, name in [
                ("mip_q50", "MIP-XGB-q50"),
                ("mip_3scenarios", "MIP-stochastic-3s(q10/q50/q90)"),
            ]:
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": key, "model_name": name,
                    "status": "failed", "pnl_eur": np.nan, "solve_time_s": None,
                })

    return pd.DataFrame(fold_rows)


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment: uncertainty_modelling iteration 4")
    print("MIP dispatch vs greedy — stochastic scenario comparison")
    print("=" * 70)

    data = load_market_data(DATA_PATH)
    print(f"Loaded {len(data)} rows from {DATA_PATH.name}\n")

    fold_df = run_backtest(data)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)

    ok = fold_df[fold_df["status"] == "ok"]

    summary = (
        ok.groupby(["model_key", "model_name"], as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            total_pnl_eur=("pnl_eur", "sum"),
            mean_pnl_per_fold=("pnl_eur", "mean"),
            std_pnl_per_fold=("pnl_eur", "std"),
        )
        .sort_values("total_pnl_eur", ascending=False)
    )

    summary["capture_pct"] = 100.0 * summary["total_pnl_eur"] / LOCKED_BASELINE_PERFECT
    summary["delta_vs_locked_eur"] = summary["total_pnl_eur"] - LOCKED_BASELINE_PNL
    summary["delta_vs_locked_pct"] = summary["capture_pct"] - LOCKED_BASELINE_CAPTURE

    summary.to_csv(output_dir / "model_summary.csv", index=False)

    print("\n\n=== SUMMARY ===")
    print(f"Locked baseline: {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)")
    print(f"Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        print(f"  {row['model_name']}:")
        print(f"    Folds: {row['n_folds']}")
        print(f"    Total PnL: {row['total_pnl_eur']:.2f} EUR")
        print(f"    Capture %: {row['capture_pct']:.2f}%")
        print(f"    Delta vs locked: {row['delta_vs_locked_eur']:+.2f} EUR ({row['delta_vs_locked_pct']:+.2f}%)")
        print(f"    Mean per fold: {row['mean_pnl_per_fold']:.2f} +/- {row['std_pnl_per_fold']:.2f} EUR")
        print()

    # Per-fold breakdown
    print("=== PER-FOLD PnL COMPARISON ===")
    pivot = ok.pivot_table(index="fold_id", columns="model_key", values="pnl_eur")
    print(pivot.to_string())
    print()

    # Deltas vs greedy point forecast
    if "greedy_point" in pivot.columns:
        for col in ["mip_point", "mip_q50", "mip_3scenarios"]:
            if col in pivot.columns:
                delta = pivot[col] - pivot["greedy_point"]
                wins = (delta > 0).sum()
                print(f"  {col} vs greedy_point: wins {wins}/{len(delta)} folds, "
                      f"mean delta = {delta.mean():+.2f} EUR/fold")

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("MIP Dispatch vs Greedy — Uncertainty Modelling Iter4", fontsize=13)

    colors = {
        "greedy_point": "steelblue",
        "mip_point": "darkorange",
        "mip_q50": "forestgreen",
        "mip_3scenarios": "crimson",
    }
    labels = {
        "greedy_point": "Greedy (MSE point forecast)",
        "mip_point": "MIP on MSE point forecast",
        "mip_q50": "MIP on q50 (multi-quantile)",
        "mip_3scenarios": "MIP stochastic 3-scenario (q10/q50/q90)",
    }

    # Cumulative PnL
    ax = axes[0]
    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])
    for key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        ax.plot(g["fold_start"], g["pnl_eur"].cumsum(),
                marker="o", color=colors.get(key, "gray"), label=labels.get(key, key))
    ax.axhline(LOCKED_BASELINE_PNL, linestyle="--", color="gray", alpha=0.7,
               label=f"Locked baseline {LOCKED_BASELINE_PNL:.0f} EUR (85.76%)")
    ax.set_title("Cumulative PnL")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()

    # Per-fold bar chart
    ax = axes[1]
    if len(pivot) > 0:
        x = np.arange(len(pivot))
        width = 0.20
        cols_to_plot = [c for c in ["greedy_point", "mip_point", "mip_q50", "mip_3scenarios"]
                        if c in pivot.columns]
        for i, col in enumerate(cols_to_plot):
            ax.bar(x + i * width, pivot[col].values, width,
                   label=labels.get(col, col), color=colors.get(col, "gray"), alpha=0.8)
    ax.set_title("Per-fold PnL")
    ax.set_xlabel("Fold")
    ax.set_ylabel("PnL (EUR)")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f"F{i}" for i in pivot.index])
    ax.axhline(0, color="black", alpha=0.3)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    fig.tight_layout()
    plot_path = output_dir / "mip_vs_greedy_pnl.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plots_dir = REPO_ROOT / "experiments" / "plots"
    plots_dir.mkdir(exist_ok=True)
    fig.savefig(plots_dir / "uncertainty_modelling_iter4.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to: {plot_path}")

    # Write markdown summary
    lines = [
        "# Experiment: uncertainty_modelling iter4 — MIP dispatch vs greedy",
        "",
        f"- Run: {run_id}",
        f"- n_estimators: {N_ESTIMATORS}, horizon: {HORIZON}h, n_folds: {N_TEST_PERIODS}",
        f"- Locked baseline (XGBoost + rolling features): {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)",
        f"- Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR",
        "",
        "## Battery Spec",
        "",
        f"- capacity={BATTERY.capacity_mwh}MWh, power={BATTERY.max_charge_power_mw}MW",
        f"- eff_charge={BATTERY.eff_charge:.4f}, eff_discharge={BATTERY.eff_discharge:.4f}",
        f"- RTE = eff_charge * eff_discharge ≈ {BATTERY.eff_charge * BATTERY.eff_discharge:.4f}",
        "",
        "## Strategies",
        "",
        "1. **Greedy MSE**: XGBoost MSE point forecast, greedy dispatch (replicate locked baseline)",
        "2. **MIP MSE**: XGBoost MSE point forecast, MILP dispatch",
        "3. **MIP q50**: MLForecastXGBoostMultiQuantile q50 forecast, MILP dispatch",
        "4. **MIP 3-scenario**: q10/q50/q90 as 3 stochastic scenarios, averaged dispatch",
        "",
        "## Model Summary",
        "",
        "| Model | Total PnL | Capture % | Delta vs Locked | Mean/Fold |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['total_pnl_eur']:.2f} EUR "
            f"| {row['capture_pct']:.2f}% "
            f"| {row['delta_vs_locked_eur']:+.2f} EUR ({row['delta_vs_locked_pct']:+.2f}%) "
            f"| {row['mean_pnl_per_fold']:.2f} +/- {row['std_pnl_per_fold']:.2f} EUR |"
        )

    lines += [
        "",
        "## Per-fold PnL",
        "",
        pivot.to_string(),
        "",
    ]

    md_path = output_dir / "backtest_summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"\nResults written to: {output_dir}")
    print(f"Summary: {md_path}")

    top_results = REPO_ROOT / "experiments" / "results" / "uncertainty_stochastic_mip.md"
    top_results.write_text("\n".join(lines) + "\n")
    print(f"Top-level summary: {top_results}")

    return summary


if __name__ == "__main__":
    main()
