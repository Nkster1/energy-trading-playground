"""Experiment: forecast_error_analysis iteration 3 — residual load lag-168 only, n=300.

Primary goal: apples-to-apples comparison against locked baseline (85.76% / 2764.56 EUR).

Changes from iter2:
- n_estimators=300 (matches locked baseline default)
- greedy PnL via simulated_trading_pnl() (matches locked baseline evaluation)
- Same fold structure as locked baseline: ForecastValidator with forecast_hour=10,
  test_frequency_days=19, n_test_periods=10, forecast_horizon=24
- residual_load with lag-168 only (drop lag-24 per iter2 finding that daily noise hurts)

Hypothesis: lag-168 only (weekly seasonality) avoids the summer daily noise problem while
still giving the model supply-demand context. Result will be directly comparable to 85.76%.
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
)

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "forecast_error_analysis_iter3"

# Exact parameters matching the locked baseline
# The locked baseline used ForecastValidator(forecast_horizon=38) — the default.
# This explains the perfect PnL upper bound of 3210.39 EUR (38h, 2 MWh, p=0.33).
N_ESTIMATORS = 300
HORIZON = 38                 # ForecastValidator default = 38h (NOT 24h)
TRAIN_DAYS = 365
FORECAST_HOUR = 10          # ForecastValidator default
N_TEST_PERIODS = 10          # ForecastValidator default
TEST_FREQUENCY_DAYS = 19     # spacing between folds
BATTERY_CAPACITY_MWH = 2.0
BATTERY_POWER_MW = 1.0
ROUND_TRIP_EFFICIENCY = 0.90
PERCENTILES = 0.33

# Locked baseline values for comparison
LOCKED_BASELINE_PNL = 2764.56      # EUR (XGBoost + rolling features, n=300, greedy)
LOCKED_BASELINE_CAPTURE = 85.76   # %
LOCKED_BASELINE_PERFECT = 3210.39  # EUR (perfect PnL upper bound)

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


def greedy_pnl_from_forecast(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Greedy PnL via simulated_trading_pnl() — matches locked baseline evaluation."""
    return simulated_trading_pnl(
        actual,
        predicted,
        battery_capacity_mwh=BATTERY_CAPACITY_MWH,
        battery_power_mw=BATTERY_POWER_MW,
        percentiles=PERCENTILES,
        round_trip_efficiency=ROUND_TRIP_EFFICIENCY,
    )


def find_fold_starts(data: pl.DataFrame) -> list:
    """Replicate ForecastValidator._find_test_timestamps() to get exact locked-baseline folds.

    Works backwards from the most recent data, spacing TEST_FREQUENCY_DAYS apart,
    picking only timestamps at FORECAST_HOUR (10:00).
    """
    min_training_size = TRAIN_DAYS * 24  # 365 * 24 = 8760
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

    print(f"Running {len(fold_starts)} folds, n_estimators={N_ESTIMATORS}")
    print("Fold dates:")
    for i, ts in enumerate(fold_starts, start=1):
        print(f"  Fold {i}: {ts}")
    print()

    fold_rows: list[dict] = []

    for fold_id, test_ts in enumerate(fold_starts, start=1):
        # Use the same slicing as ForecastValidator: train = all data before test_ts
        train_df = data.filter(pl.col("ds") < test_ts)
        # Use only the last train_hours rows (matches run_backtest's sliding window)
        if len(train_df) > train_hours:
            train_df = train_df.tail(train_hours)

        actual_df = data.filter(
            (pl.col("ds") >= test_ts)
        ).head(HORIZON)

        print(f"\nFold {fold_id}: forecast starts {test_ts} (train rows: {len(train_df)})")

        models_to_run = [
            (
                "xgboost_baseline",
                MLForecastXGBoost(
                    quantity_name="price",
                    max_horizon=HORIZON,   # 38h to match locked baseline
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
                    max_horizon=HORIZON,   # 38h to match locked baseline
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    resid_lags=[168],  # lag-168 only (weekly seasonality, no daily noise)
                    xgb_params=dict(_XGB_FULL_PARAMS),
                    model_name_override="XGB-residload168(n=300,h=38)",
                ),
            ),
        ]

        actual = actual_df["price"].to_numpy()

        for model_key, m in models_to_run:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m.fit(train_df)
                result = m.predict(horizon=HORIZON)
                predicted = result.get_point_forecast().to_numpy()

                metrics = compute_all_metrics(actual, predicted)
                g_pnl = greedy_pnl_from_forecast(actual, predicted)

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

    return pd.DataFrame(fold_rows)


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment: forecast_error_analysis iteration 3")
    print("Residual load lag-168 only vs baseline, n_estimators=300, greedy PnL")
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

    # Capture % vs locked baseline perfect PnL bound
    summary["capture_pct"] = 100.0 * summary["total_greedy_pnl_eur"] / LOCKED_BASELINE_PERFECT
    summary["delta_vs_baseline_eur"] = summary["total_greedy_pnl_eur"] - LOCKED_BASELINE_PNL
    summary["delta_vs_baseline_pct"] = summary["capture_pct"] - LOCKED_BASELINE_CAPTURE

    summary.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\n\n=== SUMMARY (greedy PnL, n=300) ===")
    print(f"Locked baseline: {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}% capture)")
    print(f"Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        print(f"  {row['model_name']}:")
        print(f"    Total greedy PnL: {row['total_greedy_pnl_eur']:.2f} EUR")
        print(f"    Capture %: {row['capture_pct']:.2f}%")
        print(f"    Delta vs baseline: {row['delta_vs_baseline_eur']:+.2f} EUR ({row['delta_vs_baseline_pct']:+.2f}% capture)")
        print(f"    Mean WAPE: {row['mean_wape']:.2f}% +/- {row['std_wape']:.2f}%")
        print()

    # Per-fold comparison
    print("=== PER-FOLD PnL COMPARISON ===")
    pivot = ok.pivot_table(index="fold_id", columns="model_key", values="greedy_pnl_eur")
    if "xgboost_baseline" in pivot.columns and "xgboost_residload168" in pivot.columns:
        pivot["delta"] = pivot["xgboost_residload168"] - pivot["xgboost_baseline"]
        print(pivot[["xgboost_baseline", "xgboost_residload168", "delta"]].to_string())

    # Plot cumulative greedy PnL
    fig, ax = plt.subplots(figsize=(11, 6))
    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])
    for model_key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        g["cumulative_pnl"] = g["greedy_pnl_eur"].cumsum()
        ax.plot(g["fold_start"], g["cumulative_pnl"], marker="o", label=group["model_name"].iloc[0])

    # Also plot locked baseline as a dashed reference
    if "xgboost_baseline" in ok["model_key"].values:
        baseline_group = ok_sorted[ok_sorted["model_key"] == "xgboost_baseline"].sort_values("fold_start")
        ax.axhline(LOCKED_BASELINE_PNL, linestyle="--", color="gray", alpha=0.6, label=f"Locked baseline {LOCKED_BASELINE_PNL:.0f} EUR")

    ax.set_title("Cumulative Greedy Battery PnL — residual load lag-168 vs baseline (n=300)")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "cumulative_pnl.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Write markdown summary
    lines = [
        "# Experiment: forecast_error_analysis iter3 — residual load lag-168 only, n=300",
        "",
        f"- Run: {run_id}",
        f"- Data: {DATA_PATH.name}",
        f"- n_estimators: {N_ESTIMATORS}",
        f"- Train: {TRAIN_DAYS} days, Horizon: {HORIZON}h, n_folds: {N_TEST_PERIODS}",
        f"- Fold spacing: {TEST_FREQUENCY_DAYS} days, forecast_hour: {FORECAST_HOUR}",
        f"- Battery: {BATTERY_CAPACITY_MWH} MWh / {BATTERY_POWER_MW} MW",
        f"- Evaluation: greedy PnL (simulated_trading_pnl, percentiles={PERCENTILES})",
        "",
        "## Comparison vs Locked Baseline",
        "",
        f"- Locked baseline (XGBoost + rolling features): {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)",
        f"- Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR",
        "",
        "## Model Summary",
        "",
        "| Model | Total Greedy PnL | Capture % | Delta vs Baseline | Mean WAPE |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['total_greedy_pnl_eur']:.2f} EUR "
            f"| {row['capture_pct']:.2f}% "
            f"| {row['delta_vs_baseline_eur']:+.2f} EUR ({row['delta_vs_baseline_pct']:+.2f}%) "
            f"| {row['mean_wape']:.2f}% |"
        )

    lines += ["", "## Per-fold delta (residload168 - baseline)", ""]
    if "xgboost_baseline" in pivot.columns and "xgboost_residload168" in pivot.columns:
        lines += ["| Fold | Baseline | Residload-168 | Delta |", "| --- | --- | --- | --- |"]
        for fold_id, row in pivot.iterrows():
            lines.append(
                f"| {fold_id} | {row['xgboost_baseline']:.2f} | {row['xgboost_residload168']:.2f} | {row['delta']:+.2f} |"
            )

    (output_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nResults written to: {output_dir}")

    # Final result for iteration log
    baseline_row = summary[summary["model_key"] == "xgboost_baseline"]
    residload_row = summary[summary["model_key"] == "xgboost_residload168"]
    if not baseline_row.empty and not residload_row.empty:
        b = baseline_row.iloc[0]
        r = residload_row.iloc[0]
        print("\n=== ITERATION RESULT ===")
        print(f"XGB-baseline (n=300):     {b['total_greedy_pnl_eur']:.2f} EUR ({b['capture_pct']:.2f}% capture)")
        print(f"XGB-residload168 (n=300): {r['total_greedy_pnl_eur']:.2f} EUR ({r['capture_pct']:.2f}% capture)")
        print(f"Delta (residload - baseline): {r['delta_vs_baseline_eur']:+.2f} EUR ({r['delta_vs_baseline_pct']:+.2f}% capture)")
        print(f"Comparison vs LOCKED baseline (85.76%): {r['capture_pct']:.2f}% ({r['delta_vs_baseline_pct']:+.2f}%)")


if __name__ == "__main__":
    main()
