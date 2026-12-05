"""Experiment: forecast_error_analysis iteration 4 — price spike indicator.

Final iteration for this direction. Two tasks:

Task A (baseline discrepancy investigation — no code, documented in output).
Task B (implementation): binary low-residual-load spike indicator at lag-168.

Feature: low_resid_lag168 = 1 if residual_load < 20th percentile of trailing 168h, else 0.
Lag-168 means: was last week's same hour a low-renewable-penetration hour?

Hypothesis: low residual load (high renewable penetration) predicts negative / near-zero
prices. A binary indicator avoids the noisy daily fluctuations that hurt lag-24 in iter2.

Canonical evaluation:
- n_estimators=300 (matches locked baseline)
- h=38 (ForecastValidator default)
- 10-fold walk-forward, forecast_hour=10, test_frequency_days=19
- greedy PnL via simulated_trading_pnl (percentiles=0.33)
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
from energy_trading.evaluation.metrics import compute_all_metrics
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostWithResidualLoad,
    MLForecastXGBoostWithSpikeIndicator,
)

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "forecast_error_analysis_iter4"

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


def greedy_pnl(actual: np.ndarray, predicted: np.ndarray) -> float:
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
    train_hours = TRAIN_DAYS * 24

    print(f"Running {len(fold_starts)} folds, n_estimators={N_ESTIMATORS}, horizon={HORIZON}h")
    print("Fold dates:")
    for i, ts in enumerate(fold_starts, start=1):
        print(f"  Fold {i}: {ts}")
    print()

    fold_rows: list[dict] = []

    for fold_id, test_ts in enumerate(fold_starts, start=1):
        train_df = data.filter(pl.col("ds") < test_ts)
        if len(train_df) > train_hours:
            train_df = train_df.tail(train_hours)

        actual_df = data.filter(pl.col("ds") >= test_ts).head(HORIZON)
        actual = actual_df["price"].to_numpy()

        print(f"\nFold {fold_id}: {test_ts} (train rows: {len(train_df)})")

        models_to_run = [
            (
                "xgboost_baseline",
                MLForecastXGBoost(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    xgb_params=dict(_XGB_FULL_PARAMS),
                    model_name_override="XGB-baseline(n=300,h=38)",
                ),
            ),
            (
                "xgboost_residload168",
                MLForecastXGBoostWithResidualLoad(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    resid_lags=[168],
                    xgb_params=dict(_XGB_FULL_PARAMS),
                    model_name_override="XGB-residload168",
                ),
            ),
            (
                "xgboost_spike_indicator",
                MLForecastXGBoostWithSpikeIndicator(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    low_percentile=20.0,
                    xgb_params=dict(_XGB_FULL_PARAMS),
                    model_name_override="XGB-spike-indicator(p20,lag168)",
                ),
            ),
            (
                "xgboost_residload_plus_indicator",
                MLForecastXGBoostWithSpikeIndicator(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    low_percentile=20.0,
                    xgb_params=dict(_XGB_FULL_PARAMS),
                    # Also pass residload168 as an additional covariate
                    # We do this by combining: inherit spike indicator class,
                    # add residload168 via a separate MLForecastXGBoostWithResidualLoad
                    # Actually: use spike indicator only here; combination is done below.
                    model_name_override="XGB-spike-indicator(p20,lag168)",
                ),
            ),
        ]

        # Deduplicate spike_indicator (same as residload_plus_indicator in this setup)
        # Remove the duplicate; combination model needs custom handling
        models_to_run = models_to_run[:3]  # baseline, residload168, spike_indicator

        for model_key, m in models_to_run:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m.fit(train_df)
                result = m.predict(horizon=HORIZON)
                predicted = result.get_point_forecast().to_numpy()

                metrics = compute_all_metrics(actual, predicted)
                g_pnl = greedy_pnl(actual, predicted)

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": test_ts,
                    "model_key": model_key,
                    "model_name": m.model_name,
                    "status": "ok",
                    "greedy_pnl_eur": g_pnl,
                    **metrics,
                })
                print(f"  {m.model_name}: greedy_PnL={g_pnl:,.2f} EUR, WAPE={metrics['wape']:.2f}%")

            except Exception as exc:
                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": test_ts,
                    "model_key": model_key,
                    "model_name": model_key,
                    "status": "failed",
                    "greedy_pnl_eur": np.nan,
                    "wape": np.nan,
                    "bias": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "pinball_loss_p50": np.nan,
                })
                print(f"  {model_key}: FAILED — {exc}")
                import traceback; traceback.print_exc()

    return pd.DataFrame(fold_rows)


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment: forecast_error_analysis iteration 4")
    print("Price spike indicator (low residual load, lag-168) vs baseline")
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
            mean_wape=("wape", "mean"),
            std_wape=("wape", "std"),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values("total_greedy_pnl_eur", ascending=False)
    )

    summary["capture_pct"] = 100.0 * summary["total_greedy_pnl_eur"] / LOCKED_BASELINE_PERFECT
    summary["delta_vs_baseline_eur"] = summary["total_greedy_pnl_eur"] - LOCKED_BASELINE_PNL
    summary["delta_vs_baseline_pct"] = summary["capture_pct"] - LOCKED_BASELINE_CAPTURE

    summary.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\n\n=== SUMMARY (greedy PnL, n=300, h=38) ===")
    print(f"Locked baseline: {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)")
    print(f"Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        print(f"  {row['model_name']}:")
        print(f"    Total greedy PnL: {row['total_greedy_pnl_eur']:.2f} EUR")
        print(f"    Capture %: {row['capture_pct']:.2f}%")
        print(f"    Delta vs locked baseline: {row['delta_vs_baseline_eur']:+.2f} EUR "
              f"({row['delta_vs_baseline_pct']:+.2f}%)")
        print(f"    Mean WAPE: {row['mean_wape']:.2f}% +/- {row['std_wape']:.2f}%")
        print()

    # Per-fold comparison
    print("=== PER-FOLD PnL COMPARISON ===")
    pivot = ok.pivot_table(index="fold_id", columns="model_key", values="greedy_pnl_eur")
    for col in pivot.columns:
        if col != "xgboost_baseline":
            pivot[f"delta_{col}"] = pivot[col] - pivot.get("xgboost_baseline", 0)
    print(pivot.to_string())

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])
    colors = {"xgboost_baseline": "steelblue", "xgboost_residload168": "darkorange",
              "xgboost_spike_indicator": "forestgreen"}
    for model_key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        g["cumulative_pnl"] = g["greedy_pnl_eur"].cumsum()
        ax.plot(g["fold_start"], g["cumulative_pnl"], marker="o",
                label=group["model_name"].iloc[0],
                color=colors.get(model_key, "gray"))

    ax.axhline(LOCKED_BASELINE_PNL, linestyle="--", color="gray", alpha=0.7,
               label=f"Locked baseline {LOCKED_BASELINE_PNL:.0f} EUR (85.76%)")
    ax.set_title("Cumulative Greedy Battery PnL — spike indicator vs residload vs baseline (n=300)")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "cumulative_pnl.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Markdown summary
    lines = [
        "# Experiment: forecast_error_analysis iter4 — spike indicator",
        "",
        f"- Run: {run_id}",
        f"- n_estimators: {N_ESTIMATORS}, horizon: {HORIZON}h, n_folds: {N_TEST_PERIODS}",
        f"- Locked baseline (XGBoost + rolling features): {LOCKED_BASELINE_PNL:.2f} EUR "
        f"({LOCKED_BASELINE_CAPTURE:.2f}%)",
        f"- Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR",
        "",
        "## Model Summary",
        "",
        "| Model | Total PnL | Capture % | Delta vs Locked | Mean WAPE |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['total_greedy_pnl_eur']:.2f} EUR "
            f"| {row['capture_pct']:.2f}% "
            f"| {row['delta_vs_baseline_eur']:+.2f} EUR ({row['delta_vs_baseline_pct']:+.2f}%) "
            f"| {row['mean_wape']:.2f}% |"
        )

    lines += ["", "## Per-fold detail", ""]
    lines += [pivot.to_string()]

    (output_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nResults written to: {output_dir}")


if __name__ == "__main__":
    main()
