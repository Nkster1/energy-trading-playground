"""Experiment: uncertainty_modelling iteration 1 — quantile-filtered greedy PnL.

Hypothesis: using the p20 quantile for charge-hour selection and p80 quantile for
discharge-hour selection improves PnL capture by reducing the risk of acting on
hours that look cheap/expensive in expectation but turn out to be wrong.

Three models compared:
1. XGB-baseline (point-forecast greedy, 90.14% in iter4)
2. XGB-residload168 (point-forecast greedy with residual load, 90.76% best in iter4)
3. XGB-MultiQuantile(q20,q50,q80) with quantile-filtered greedy

The quantile-filtered strategy:
- Charge candidates: hours where q20 forecast < p33 threshold of q20 distribution
- Discharge candidates: hours where q80 forecast > p67 threshold of q80 distribution

Canonical evaluation parameters:
- n_estimators=300, horizon=38h, n_folds=10
- forecast_hour=10, test_frequency_days=19
- greedy PnL (percentiles=0.33), battery 2MWh/1MW, rte=0.90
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
from energy_trading.evaluation.pnl import greedy_pnl as _greedy_pnl_battery, quantile_filtered_greedy_pnl
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostMultiQuantile,
    MLForecastXGBoostWithResidualLoad,
)
from energy_trading.types import BatterySpec

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "uncertainty_modelling_iter1"

# Canonical evaluation parameters matching locked baseline
N_ESTIMATORS = 300
HORIZON = 38
TRAIN_DAYS = 365
FORECAST_HOUR = 10
N_TEST_PERIODS = 10
TEST_FREQUENCY_DAYS = 19

# Battery spec matching the locked baseline evaluation (from simple_battery_simulator)
BATTERY_CAPACITY_MWH = 2.0
BATTERY_POWER_MW = 1.0
ROUND_TRIP_EFFICIENCY = 0.90
PERCENTILES = 0.33

# Battery spec for the new pnl.py functions
_BATTERY = BatterySpec(
    name="canonical",
    capacity_mwh=BATTERY_CAPACITY_MWH,
    initial_soc_mwh=0.0,
    max_charge_power_mw=BATTERY_POWER_MW,
    max_discharge_power_mw=BATTERY_POWER_MW,
    eff_charge=ROUND_TRIP_EFFICIENCY ** 0.5,
    eff_discharge=ROUND_TRIP_EFFICIENCY ** 0.5,
    min_soc_mwh=0.0,
    max_soc_mwh=BATTERY_CAPACITY_MWH,
)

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


def legacy_greedy_pnl(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Legacy greedy PnL — matches locked baseline exactly."""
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

        # --- Model 1: XGBoost baseline (point-forecast greedy) ---
        m_baseline = MLForecastXGBoost(
            quantity_name="price",
            max_horizon=HORIZON,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            xgb_params=dict(_XGB_FULL_PARAMS),
            model_name_override="XGB-baseline(n=300,h=38)",
        )

        # --- Model 2: XGBoost residload168 (best from direction 1) ---
        m_residload = MLForecastXGBoostWithResidualLoad(
            quantity_name="price",
            max_horizon=HORIZON,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            resid_lags=[168],
            xgb_params=dict(_XGB_FULL_PARAMS),
            model_name_override="XGB-residload168",
        )

        # --- Model 3: MultiQuantile (q20, q50, q80) with quantile-filtered greedy ---
        m_multiq = MLForecastXGBoostMultiQuantile(
            quantity_name="price",
            quantiles=(0.20, 0.50, 0.80),
            max_horizon=HORIZON,
            freq="1h",
            lags=_XGB_LAGS,
            xgb_params={k: v for k, v in _XGB_FULL_PARAMS.items()
                        if k not in ("objective", "quantile_alpha")},
            rolling_windows=[24, 168],
        )

        models_to_run = [
            ("xgboost_baseline", m_baseline),
            ("xgboost_residload168", m_residload),
            ("xgboost_multiq_filtered", m_multiq),
        ]

        for model_key, m in models_to_run:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m.fit(train_df)
                result = m.predict(horizon=HORIZON)
                predicted = result.get_point_forecast().to_numpy()
                metrics = compute_all_metrics(actual, predicted)

                # Point-forecast greedy PnL (for all models, for comparison)
                g_pnl_point = legacy_greedy_pnl(actual, predicted)

                # Quantile-filtered PnL (only meaningful for multiq model)
                g_pnl_qfiltered = g_pnl_point  # default: same as point
                if model_key == "xgboost_multiq_filtered":
                    q20_col = "price_q20"
                    q80_col = "price_q80"
                    if q20_col in result.forecast_df.columns and q80_col in result.forecast_df.columns:
                        q20 = result.forecast_df[q20_col].to_numpy()
                        q80 = result.forecast_df[q80_col].to_numpy()
                        g_pnl_qfiltered = quantile_filtered_greedy_pnl(
                            actual_prices=actual,
                            point_forecast=predicted,
                            q20_forecast=q20,
                            q80_forecast=q80,
                            battery=_BATTERY,
                            trading_fraction=PERCENTILES,
                        )

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": test_ts,
                    "model_key": model_key,
                    "model_name": m.model_name,
                    "status": "ok",
                    "greedy_pnl_point_eur": g_pnl_point,
                    "greedy_pnl_qfiltered_eur": g_pnl_qfiltered,
                    **metrics,
                })
                print(
                    f"  {m.model_name}: point_greedy={g_pnl_point:,.2f} EUR"
                    + (f"  qfiltered={g_pnl_qfiltered:,.2f} EUR" if model_key == "xgboost_multiq_filtered" else "")
                    + f"  WAPE={metrics['wape']:.2f}%"
                )

            except Exception as exc:
                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": test_ts,
                    "model_key": model_key,
                    "model_name": model_key,
                    "status": "failed",
                    "greedy_pnl_point_eur": np.nan,
                    "greedy_pnl_qfiltered_eur": np.nan,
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

    print("Experiment: uncertainty_modelling iteration 1")
    print("Quantile-filtered greedy PnL (q20/q80) vs baseline")
    print("=" * 70)

    data = load_market_data(DATA_PATH)
    print(f"Loaded {len(data)} rows from {DATA_PATH.name}\n")

    fold_df = run_backtest(data)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)

    ok = fold_df[fold_df["status"] == "ok"]

    # For the multiq model, use q-filtered PnL; for others use point-forecast PnL
    def effective_pnl(row: pd.Series) -> float:
        if row["model_key"] == "xgboost_multiq_filtered":
            return row["greedy_pnl_qfiltered_eur"]
        return row["greedy_pnl_point_eur"]

    ok = ok.copy()
    ok["effective_pnl_eur"] = ok.apply(effective_pnl, axis=1)

    summary = (
        ok.groupby(["model_key", "model_name"], as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            total_pnl_eur=("effective_pnl_eur", "sum"),
            total_point_pnl_eur=("greedy_pnl_point_eur", "sum"),
            total_qfiltered_pnl_eur=("greedy_pnl_qfiltered_eur", "sum"),
            mean_wape=("wape", "mean"),
            std_wape=("wape", "std"),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values("total_pnl_eur", ascending=False)
    )

    summary["capture_pct"] = 100.0 * summary["total_pnl_eur"] / LOCKED_BASELINE_PERFECT
    summary["delta_vs_baseline_eur"] = summary["total_pnl_eur"] - LOCKED_BASELINE_PNL
    summary["delta_vs_baseline_pct"] = summary["capture_pct"] - LOCKED_BASELINE_CAPTURE

    summary.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\n\n=== SUMMARY (n=300, h=38, 10 folds) ===")
    print(f"Locked baseline: {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)")
    print(f"Direction-1 best: XGB-residload168 = 2913.91 EUR (90.76%)")
    print(f"Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        if row["model_key"] == "xgboost_multiq_filtered":
            pnl_label = f"q-filtered={row['total_qfiltered_pnl_eur']:.2f} EUR  point={row['total_point_pnl_eur']:.2f} EUR"
        else:
            pnl_label = f"{row['total_pnl_eur']:.2f} EUR"
        print(f"  {row['model_name']}:")
        print(f"    Total PnL: {pnl_label}")
        print(f"    Capture %: {row['capture_pct']:.2f}%")
        print(f"    Delta vs locked baseline: {row['delta_vs_baseline_eur']:+.2f} EUR "
              f"({row['delta_vs_baseline_pct']:+.2f}%)")
        print(f"    Mean WAPE: {row['mean_wape']:.2f}% +/- {row['std_wape']:.2f}%")
        print()

    # Per-fold detail for effective PnL
    pivot_key = ok.copy()
    pivot_key = pivot_key.pivot_table(index="fold_id", columns="model_key", values="effective_pnl_eur")
    for col in list(pivot_key.columns):
        if col != "xgboost_baseline":
            pivot_key[f"delta_{col}"] = pivot_key[col] - pivot_key.get("xgboost_baseline", 0)
    print("=== PER-FOLD PnL COMPARISON (effective PnL) ===")
    print(pivot_key.to_string())

    # Cumulative PnL plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = {
        "xgboost_baseline": "steelblue",
        "xgboost_residload168": "darkorange",
        "xgboost_multiq_filtered": "forestgreen",
    }
    labels = {
        "xgboost_baseline": "XGB-baseline (point)",
        "xgboost_residload168": "XGB-residload168 (point)",
        "xgboost_multiq_filtered": "XGB-MultiQ q-filtered",
    }

    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])

    ax = axes[0]
    for model_key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        g = g.copy()
        g["cumulative_pnl"] = g["effective_pnl_eur"].cumsum()
        ax.plot(g["fold_start"], g["cumulative_pnl"], marker="o",
                label=labels.get(model_key, model_key),
                color=colors.get(model_key, "gray"))

    ax.axhline(LOCKED_BASELINE_PNL, linestyle="--", color="gray", alpha=0.7,
               label=f"Locked baseline {LOCKED_BASELINE_PNL:.0f} EUR (85.76%)")
    ax.set_title("Cumulative Greedy PnL — quantile-filtered vs baselines")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()

    # For multiq model: compare point vs q-filtered per fold
    ax2 = axes[1]
    multiq_ok = ok_sorted[ok_sorted["model_key"] == "xgboost_multiq_filtered"].sort_values("fold_start")
    if len(multiq_ok) > 0:
        x = range(len(multiq_ok))
        width = 0.35
        ax2.bar([xi - width / 2 for xi in x], multiq_ok["greedy_pnl_point_eur"].values,
                width, label="MultiQ point-forecast", color="lightblue", edgecolor="steelblue")
        ax2.bar([xi + width / 2 for xi in x], multiq_ok["greedy_pnl_qfiltered_eur"].values,
                width, label="MultiQ q-filtered", color="lightgreen", edgecolor="forestgreen")
        ax2.set_xticks(list(x))
        ax2.set_xticklabels([str(ts.date()) for ts in multiq_ok["fold_start"]], rotation=45, ha="right")
        ax2.set_title("MultiQuantile: point-forecast vs q-filtered greedy (per fold)")
        ax2.set_ylabel("PnL (EUR)")
        ax2.legend()
        ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_dir / "cumulative_pnl.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Markdown summary
    lines = [
        "# Experiment: uncertainty_modelling iter1 — quantile-filtered greedy",
        "",
        f"- Run: {run_id}",
        f"- n_estimators: {N_ESTIMATORS}, horizon: {HORIZON}h, n_folds: {N_TEST_PERIODS}",
        f"- Locked baseline (XGBoost + rolling features): {LOCKED_BASELINE_PNL:.2f} EUR "
        f"({LOCKED_BASELINE_CAPTURE:.2f}%)",
        f"- Direction-1 best: XGB-residload168 = 2913.91 EUR (90.76%)",
        f"- Perfect PnL upper bound: {LOCKED_BASELINE_PERFECT:.2f} EUR",
        "",
        "## Model Summary",
        "",
        "| Model | Total PnL | Capture % | Delta vs Locked | Delta vs Dir1 Best | Mean WAPE |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    dir1_best_pnl = 2913.91
    for _, row in summary.iterrows():
        delta_dir1 = row["total_pnl_eur"] - dir1_best_pnl
        delta_dir1_pct = row["capture_pct"] - 90.76
        lines.append(
            f"| {row['model_name']} | {row['total_pnl_eur']:.2f} EUR "
            f"| {row['capture_pct']:.2f}% "
            f"| {row['delta_vs_baseline_eur']:+.2f} EUR ({row['delta_vs_baseline_pct']:+.2f}%) "
            f"| {delta_dir1:+.2f} EUR ({delta_dir1_pct:+.2f}%) "
            f"| {row['mean_wape']:.2f}% |"
        )

    lines += ["", "## Per-fold detail (effective PnL)", ""]
    lines += [pivot_key.to_string()]

    # Also add multiq point vs filtered comparison
    if len(multiq_ok) > 0:
        lines += ["", "## MultiQuantile: point-forecast vs q-filtered per fold", ""]
        comp = multiq_ok[["fold_id", "fold_start", "greedy_pnl_point_eur", "greedy_pnl_qfiltered_eur"]].copy()
        comp["delta"] = comp["greedy_pnl_qfiltered_eur"] - comp["greedy_pnl_point_eur"]
        lines += [comp.to_string(index=False)]

    (output_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nResults written to: {output_dir}")


if __name__ == "__main__":
    main()
