"""Experiment: uncertainty_modelling iteration 3 — quantile-based trading strategies.

Compare three trading strategies under the canonical evaluation protocol:

1. Point forecast (baseline): MLForecastXGBoost standard MSE model — replicate baseline ~85.76%
2. Q50 trading: MLForecastXGBoostMultiQuantile (q10/q50/q90), use q50 as point forecast
3. Conservative quantile trading:
   - Charge hours: lowest N% of q10 (pessimistic cheap — charge only when even q10 is low)
   - Discharge hours: highest N% of q90 (optimistic expensive — discharge when even q90 is high)
   Hypothesis: wider spread reduces bad dispatch decisions by requiring stronger signal.

Canonical evaluation parameters:
- n_estimators=300, horizon=38h, 10-fold, forecast_hour=10, test_frequency_days=19
- greedy simulated_trading_pnl (percentiles=0.33)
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
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostMultiQuantile,
)

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "uncertainty_modelling_iter3"

# Canonical evaluation parameters matching locked baseline
N_ESTIMATORS = 300
HORIZON = 38
TRAIN_DAYS = 365
FORECAST_HOUR = 10
N_TEST_PERIODS = 10
TEST_FREQUENCY_DAYS = 19
BATTERY_CAPACITY_MWH = 2.0
BATTERY_POWER_MW = 1.0
ROUND_TRIP_EFFICIENCY = 0.90
PERCENTILES = 0.33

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


def greedy_pnl_from_split(actual: np.ndarray, charge_signal: np.ndarray, discharge_signal: np.ndarray) -> float:
    """
    Greedy PnL using separate signals for charge and discharge decisions.

    charge_signal: lower percentile of this → charge hours
    discharge_signal: upper percentile of this → discharge hours

    Uses actual prices for PnL calculation (no look-ahead).
    """
    n = len(actual)
    n_sel = max(1, int(np.ceil(n * PERCENTILES)))

    charge_threshold = np.percentile(charge_signal, PERCENTILES * 100)
    discharge_threshold = np.percentile(discharge_signal, 100 - PERCENTILES * 100)

    ci_all = np.where(charge_signal <= charge_threshold)[0]
    di_all = np.where(discharge_signal >= discharge_threshold)[0]

    if len(ci_all) == 0 or len(di_all) == 0:
        return 0.0

    ci = ci_all[np.argsort(charge_signal[ci_all])][:n_sel]
    di = di_all[np.argsort(discharge_signal[di_all])[::-1]][:n_sel]

    soc = 0.0
    total_cost = 0.0
    meph = BATTERY_POWER_MW
    rte = ROUND_TRIP_EFFICIENCY

    for idx in ci:
        drawn = min(meph, (BATTERY_CAPACITY_MWH - soc) / rte)
        if drawn > 0:
            soc += drawn * rte
            total_cost += drawn * actual[idx]

    for idx in di:
        avail = min(meph, soc)
        if avail > 0:
            sold = avail * rte
            soc -= avail
            total_cost -= sold * actual[idx]

    return -total_cost


def greedy_pnl(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Standard greedy PnL using single point forecast."""
    return simulated_trading_pnl(
        actual,
        predicted,
        battery_capacity_mwh=BATTERY_CAPACITY_MWH,
        battery_power_mw=BATTERY_POWER_MW,
        percentiles=PERCENTILES,
        round_trip_efficiency=ROUND_TRIP_EFFICIENCY,
    )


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

        # ---- Strategy 1: Point forecast (MSE XGBoost — replicates locked baseline) ----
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

            pnl_point = greedy_pnl(actual, y_point)
            fold_rows.append({
                "fold_id": fold_id, "fold_start": test_ts,
                "model_key": "point_forecast",
                "model_name": "XGB-point(MSE,n=300)",
                "status": "ok",
                "greedy_pnl_eur": pnl_point,
            })
            print(f"  [1] Point forecast: PnL={pnl_point:,.2f} EUR")
        except Exception as exc:
            print(f"  [1] Point forecast FAILED: {exc}")
            fold_rows.append({
                "fold_id": fold_id, "fold_start": test_ts,
                "model_key": "point_forecast",
                "model_name": "XGB-point(MSE,n=300)",
                "status": "failed",
                "greedy_pnl_eur": np.nan,
            })

        # ---- Strategy 2 & 3: Multi-quantile model (q10/q50/q90) ----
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

            y_q10 = quantile_result.forecast_df["price_q10"].to_numpy()
            y_q50 = quantile_result.forecast_df["price_q50"].to_numpy()
            y_q90 = quantile_result.forecast_df["price_q90"].to_numpy()

            # Strategy 2: Q50 trading (median forecast as point forecast)
            pnl_q50 = greedy_pnl(actual, y_q50)
            fold_rows.append({
                "fold_id": fold_id, "fold_start": test_ts,
                "model_key": "q50_trading",
                "model_name": "XGB-multiquantile-q50(n=300)",
                "status": "ok",
                "greedy_pnl_eur": pnl_q50,
            })
            print(f"  [2] Q50 trading:    PnL={pnl_q50:,.2f} EUR")

            # Strategy 3: Conservative quantile trading (q10 for charge, q90 for discharge)
            pnl_conservative = greedy_pnl_from_split(actual, y_q10, y_q90)
            fold_rows.append({
                "fold_id": fold_id, "fold_start": test_ts,
                "model_key": "conservative_quantile",
                "model_name": "XGB-multiquantile-conservative(q10↓,q90↑,n=300)",
                "status": "ok",
                "greedy_pnl_eur": pnl_conservative,
            })
            print(f"  [3] Conservative:   PnL={pnl_conservative:,.2f} EUR")

        except Exception as exc:
            import traceback
            print(f"  [2,3] Multi-quantile FAILED: {exc}")
            traceback.print_exc()
            for key, name in [
                ("q50_trading", "XGB-multiquantile-q50(n=300)"),
                ("conservative_quantile", "XGB-multiquantile-conservative(q10↓,q90↑,n=300)"),
            ]:
                fold_rows.append({
                    "fold_id": fold_id, "fold_start": test_ts,
                    "model_key": key,
                    "model_name": name,
                    "status": "failed",
                    "greedy_pnl_eur": np.nan,
                })

    return pd.DataFrame(fold_rows)


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment: uncertainty_modelling iteration 3")
    print("Quantile-based trading strategies vs point forecast baseline")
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
            total_greedy_pnl_eur=("greedy_pnl_eur", "sum"),
            mean_pnl_per_fold=("greedy_pnl_eur", "mean"),
            std_pnl_per_fold=("greedy_pnl_eur", "std"),
        )
        .sort_values("total_greedy_pnl_eur", ascending=False)
    )

    summary["capture_pct"] = 100.0 * summary["total_greedy_pnl_eur"] / LOCKED_BASELINE_PERFECT
    summary["delta_vs_locked_eur"] = summary["total_greedy_pnl_eur"] - LOCKED_BASELINE_PNL
    summary["delta_vs_locked_pct"] = summary["capture_pct"] - LOCKED_BASELINE_CAPTURE

    summary.to_csv(output_dir / "model_summary.csv", index=False)

    print("\n\n=== SUMMARY (greedy PnL, n=300, h=38) ===")
    print(f"Locked baseline: {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)")
    print(f"Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        print(f"  {row['model_name']}:")
        print(f"    Folds: {row['n_folds']}")
        print(f"    Total greedy PnL: {row['total_greedy_pnl_eur']:.2f} EUR")
        print(f"    Capture %: {row['capture_pct']:.2f}%")
        print(f"    Delta vs locked baseline: {row['delta_vs_locked_eur']:+.2f} EUR "
              f"({row['delta_vs_locked_pct']:+.2f}%)")
        print(f"    Mean per fold: {row['mean_pnl_per_fold']:.2f} +/- {row['std_pnl_per_fold']:.2f} EUR")
        print()

    # Per-fold breakdown
    print("=== PER-FOLD PnL COMPARISON ===")
    pivot = ok.pivot_table(index="fold_id", columns="model_key", values="greedy_pnl_eur")
    print(pivot.to_string())
    print()

    # Deltas vs point forecast
    if "point_forecast" in pivot.columns:
        for col in ["q50_trading", "conservative_quantile"]:
            if col in pivot.columns:
                delta = pivot[col] - pivot["point_forecast"]
                wins = (delta > 0).sum()
                print(f"  {col} vs point_forecast: wins {wins}/{len(delta)} folds, "
                      f"mean delta = {delta.mean():+.2f} EUR/fold")

    # Plot: cumulative PnL over folds
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Quantile Trading Strategies vs Point Forecast — Uncertainty Modelling Iter3", fontsize=13)

    colors = {
        "point_forecast": "steelblue",
        "q50_trading": "darkorange",
        "conservative_quantile": "forestgreen",
    }
    labels = {
        "point_forecast": "Point forecast (MSE, n=300)",
        "q50_trading": "Q50 trading (multi-quantile)",
        "conservative_quantile": "Conservative (q10↓, q90↑)",
    }

    # Cumulative PnL
    ax = axes[0]
    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])
    for key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        ax.plot(g["fold_start"], g["greedy_pnl_eur"].cumsum(),
                marker="o", color=colors.get(key, "gray"), label=labels.get(key, key))
    ax.axhline(LOCKED_BASELINE_PNL, linestyle="--", color="gray", alpha=0.7,
               label=f"Locked baseline {LOCKED_BASELINE_PNL:.0f} EUR (85.76%)")
    ax.set_title("Cumulative Greedy PnL")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.autofmt_xdate()

    # Per-fold bar chart
    ax = axes[1]
    if len(pivot) > 0:
        x = np.arange(len(pivot))
        width = 0.25
        cols_to_plot = [c for c in ["point_forecast", "q50_trading", "conservative_quantile"]
                        if c in pivot.columns]
        for i, col in enumerate(cols_to_plot):
            ax.bar(x + i * width, pivot[col].values, width,
                   label=labels.get(col, col),
                   color=colors.get(col, "gray"), alpha=0.8)
    ax.set_title("Per-fold PnL")
    ax.set_xlabel("Fold")
    ax.set_ylabel("PnL (EUR)")
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"F{i}" for i in pivot.index])
    ax.axhline(0, color="black", alpha=0.3)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9)

    fig.tight_layout()
    plot_path = output_dir / "quantile_trading_pnl.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    # Also save to top-level experiments/plots for easy access
    plots_dir = REPO_ROOT / "experiments" / "plots"
    plots_dir.mkdir(exist_ok=True)
    fig.savefig(plots_dir / "uncertainty_modelling_iter3.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to: {plot_path}")

    # Markdown summary
    lines = [
        "# Experiment: uncertainty_modelling iter3 — quantile trading strategies",
        "",
        f"- Run: {run_id}",
        f"- n_estimators: {N_ESTIMATORS}, horizon: {HORIZON}h, n_folds: {N_TEST_PERIODS}",
        f"- Locked baseline (XGBoost + rolling features): {LOCKED_BASELINE_PNL:.2f} EUR "
        f"({LOCKED_BASELINE_CAPTURE:.2f}%)",
        f"- Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR",
        "",
        "## Strategies",
        "",
        "1. **Point forecast (MSE)**: standard XGBoost MSE — replicate locked baseline",
        "2. **Q50 trading**: MLForecastXGBoostMultiQuantile(q10/q50/q90), use q50 as point forecast",
        "3. **Conservative quantile trading**: charge on lowest q10 hours, discharge on highest q90 hours",
        "",
        "## Model Summary",
        "",
        "| Model | Total PnL | Capture % | Delta vs Locked | Mean/Fold |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['total_greedy_pnl_eur']:.2f} EUR "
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

    # Also write to top-level results dir for easy access
    top_results = REPO_ROOT / "experiments" / "results" / "uncertainty_quantile_trading.md"
    top_results.write_text("\n".join(lines) + "\n")
    print(f"Top-level summary: {top_results}")

    return summary


if __name__ == "__main__":
    main()
