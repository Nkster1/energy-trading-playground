"""Experiment: forecast_error_analysis iteration 2 — residual load as covariate.

Residual load = demand - gen_solar - gen_wind_onshore - gen_wind_offshore.
Compare XGB-residload vs XGB-plain (same n_estimators=50) to isolate the
effect of the composite supply-demand balance feature.

Setup matches iteration 1:
- 10-fold walk-forward (same fold starts)
- 365-day train, 24h horizon, step=456h
- 2 MWh / 1 MW battery, no degradation cost
- n_estimators=50 for speed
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

# Add examples/ to path for walk_forward_common
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "examples"))

from walk_forward_common import load_market_data, _XGB_LAGS, _XGB_BASE_PARAMS
from energy_trading.evaluation.metrics import compute_all_metrics
from energy_trading.evaluation.pnl import greedy_pnl, mip_pnl
from energy_trading.forecast.models.base import ForecastResult
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostWithResidualLoad,
)
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.types import BatterySpec

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUTPUT_ROOT = REPO_ROOT / "experiments" / "results" / "forecast_error_analysis_iter2"

TRAIN_DAYS = 365
HORIZON = 24
STEP_HOURS = 456
BATTERY_CAPACITY_MWH = 2.0
BATTERY_POWER_MW = 1.0
PERCENTILES = 0.33

# Same backtest window as iter1: 174 days = 4176 hours
BACKTEST_DAYS = 174


def make_battery() -> BatterySpec:
    eff = float(np.sqrt(0.90))
    return BatterySpec(
        name="Backtest_Battery",
        capacity_mwh=BATTERY_CAPACITY_MWH,
        initial_soc_mwh=BATTERY_CAPACITY_MWH / 2,
        max_charge_power_mw=BATTERY_POWER_MW,
        max_discharge_power_mw=BATTERY_POWER_MW,
        eff_charge=eff,
        eff_discharge=eff,
        min_soc_mwh=0.0,
        max_soc_mwh=BATTERY_CAPACITY_MWH,
        degradation_cost_per_mwh=0.0,
        max_cycles_per_day=None,
    )


def mip_pnl_from_forecast(actual_df: pl.DataFrame, forecast_result: ForecastResult, battery: BatterySpec) -> dict:
    opt_input = forecast_result.to_single()
    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()
    actual_prices = actual_df["price"].to_numpy()
    charge = result.charge[0, 0, :]
    discharge = result.discharge[0, 0, :]
    realized_pnl = mip_pnl(actual_prices, charge, discharge, 0.0)
    return {"mip_realized_pnl_eur": realized_pnl, "mip_solve_time_s": float(result.solve_time)}


def run_backtest(data: pl.DataFrame) -> pd.DataFrame:
    train_hours = TRAIN_DAYS * 24
    backtest_hours = BACKTEST_DAYS * 24
    backtest_start = max(train_hours, len(data) - backtest_hours)
    fold_starts = list(range(backtest_start, len(data) - HORIZON + 1, STEP_HOURS))

    xgb_params = {**_XGB_BASE_PARAMS}  # n_estimators=50

    models = {
        "xgboost": MLForecastXGBoost(
            quantity_name="price",
            max_horizon=HORIZON,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            xgb_params=dict(xgb_params),
            model_name_override="XGB-plain",
        ),
        "xgboost_residload": MLForecastXGBoostWithResidualLoad(
            quantity_name="price",
            max_horizon=HORIZON,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            resid_lags=[24, 168],
            xgb_params=dict(xgb_params),
            model_name_override="XGB-residload",
        ),
    }

    fold_rows: list[dict] = []

    for fold_id, test_start in enumerate(fold_starts, start=1):
        train_start = test_start - train_hours
        train_df = data.slice(train_start, train_hours)
        actual_df = data.slice(test_start, HORIZON)
        fold_start_ds = actual_df["ds"][0]

        print(f"\nFold {fold_id}: forecast starts {fold_start_ds}")

        battery = make_battery()

        for model_key, model in models.items():
            # Re-instantiate to avoid state contamination between folds
            if model_key == "xgboost":
                m = MLForecastXGBoost(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    xgb_params=dict(xgb_params),
                    model_name_override="XGB-plain",
                )
            else:
                m = MLForecastXGBoostWithResidualLoad(
                    quantity_name="price",
                    max_horizon=HORIZON,
                    freq="1h",
                    lags=_XGB_LAGS,
                    rolling_windows=[24, 168],
                    resid_lags=[24, 168],
                    xgb_params=dict(xgb_params),
                    model_name_override="XGB-residload",
                )

            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    m.fit(train_df)
                result = m.predict(horizon=HORIZON)

                actual = actual_df["price"].to_numpy()
                predicted = result.get_point_forecast().to_numpy()
                metrics = compute_all_metrics(actual, predicted)

                g_pnl = greedy_pnl(actual, predicted, battery, PERCENTILES)
                mip_info = mip_pnl_from_forecast(actual_df, result, battery)

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": m.model_name,
                    "status": "ok",
                    "pnl_eur": mip_info["mip_realized_pnl_eur"],
                    "greedy_pnl_eur": g_pnl,
                    **mip_info,
                    **metrics,
                })
                print(f"  {m.model_name}: MIP PnL={mip_info['mip_realized_pnl_eur']:,.2f} EUR, WAPE={metrics['wape']:.2f}%")

            except Exception as exc:
                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": model_key,
                    "status": "failed",
                    "pnl_eur": np.nan,
                    "greedy_pnl_eur": np.nan,
                    "mip_realized_pnl_eur": np.nan,
                    "mip_solve_time_s": np.nan,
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

    print("Experiment: forecast_error_analysis iteration 2 — residual load feature")
    print("=" * 70)

    data = load_market_data(DATA_PATH)
    print(f"Loaded {len(data)} rows from {DATA_PATH.name}")

    fold_df = run_backtest(data)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)

    ok = fold_df[fold_df["status"] == "ok"]

    summary = (
        ok.groupby(["model_key", "model_name"], as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            total_pnl_eur=("pnl_eur", "sum"),
            total_greedy_pnl_eur=("greedy_pnl_eur", "sum"),
            mean_wape=("wape", "mean"),
            mean_rmse=("rmse", "mean"),
        )
        .sort_values("total_pnl_eur", ascending=False)
    )

    # Perfect PnL upper bound from iter1: 4987.87 EUR
    PERFECT_PNL = 4987.87
    summary["capture_pct"] = 100.0 * summary["total_pnl_eur"] / PERFECT_PNL

    summary.to_csv(output_dir / "model_metrics.csv", index=False)

    print("\n\n=== SUMMARY ===")
    print(summary[["model_key", "total_pnl_eur", "capture_pct", "mean_wape"]].to_string(index=False))

    # Per-fold comparison
    print("\n=== PER-FOLD PnL ===")
    pivot = ok.pivot_table(index="fold_id", columns="model_key", values="pnl_eur")
    if "xgboost" in pivot.columns and "xgboost_residload" in pivot.columns:
        pivot["delta"] = pivot["xgboost_residload"] - pivot["xgboost"]
        print(pivot[["xgboost", "xgboost_residload", "delta"]].to_string())

    # Plot cumulative PnL
    fig, ax = plt.subplots(figsize=(11, 6))
    ok_sorted = ok.copy()
    ok_sorted["fold_start"] = pd.to_datetime(ok_sorted["fold_start"])
    for model_key, group in ok_sorted.groupby("model_key"):
        g = group.sort_values("fold_start")
        g["cumulative_pnl"] = g["pnl_eur"].cumsum()
        ax.plot(g["fold_start"], g["cumulative_pnl"], marker="o", label=group["model_name"].iloc[0])
    ax.set_title("Cumulative MIP Battery PnL — residual load experiment")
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
        "# Experiment: forecast_error_analysis iter2 — residual load feature",
        "",
        f"- Run: {run_id}",
        f"- Data: {DATA_PATH.name}",
        f"- Train: {TRAIN_DAYS} days, Horizon: {HORIZON}h, Step: {STEP_HOURS}h, n_folds: {fold_df['fold_id'].nunique()}",
        f"- Battery: {BATTERY_CAPACITY_MWH} MWh / {BATTERY_POWER_MW} MW",
        "",
        "## Model Summary",
        "",
        "| Model | Total MIP PnL | Capture % | Mean WAPE |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        lines.append(f"| {row['model_name']} | {row['total_pnl_eur']:.2f} EUR | {row['capture_pct']:.2f}% | {row['mean_wape']:.2f}% |")

    lines += ["", "## Per-fold delta (residload - plain)", ""]
    if "xgboost" in pivot.columns and "xgboost_residload" in pivot.columns:
        lines += ["| Fold | XGB-plain | XGB-residload | Delta |", "| --- | --- | --- | --- |"]
        for fold_id, row in pivot.iterrows():
            lines.append(f"| {fold_id} | {row['xgboost']:.2f} | {row['xgboost_residload']:.2f} | {row['delta']:+.2f} |")

    (output_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nResults written to: {output_dir}")


if __name__ == "__main__":
    main()
