"""Fast 3-fold experiment: deterministic MIP (q50) vs two-stage MIP (q10/q50/q90).

Compare:
  1. MIP point forecast (q50 deterministic, single-scenario, two_stage=False)
  2. MIP two-stage (3 scenarios q10/q50/q90, two_stage=True, q50 recourse=scenario 1)

n_estimators=100, n_folds=3 for speed.
"""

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
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "examples"))

from walk_forward_common import load_market_data, _XGB_LAGS
from energy_trading.evaluation.pnl import mip_pnl
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostMultiQuantile,
)
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.types import BatterySpec, OptimizationInput, PriceTrajectory

DATA_PATH = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"

N_ESTIMATORS = 100
HORIZON = 38
TRAIN_DAYS = 365
FORECAST_HOUR = 10
N_TEST_PERIODS = 3
TEST_FREQUENCY_DAYS = 19

_RTE_EFF = 0.9487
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
)

LOCKED_BASELINE_PNL = 2764.56
LOCKED_BASELINE_CAPTURE = 85.76
LOCKED_BASELINE_PERFECT = 3210.39

_XGB_POINT_PARAMS = {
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


def prices_to_single_scenario(prices: np.ndarray) -> OptimizationInput:
    base = np.datetime64("2020-01-01T00:00", "ns")
    ds = np.array([base + np.timedelta64(i, "h") for i in range(len(prices))], dtype="datetime64[ns]")
    trajectory = PriceTrajectory(ds=ds, prices=prices.astype(np.float64), freq="1h")
    return OptimizationInput(trajectories=[trajectory], quantity_name="price")


def run_mip(actual: np.ndarray, opt_input: OptimizationInput, *, two_stage: bool, scenario_idx: int) -> tuple[float, float]:
    optimizer = BatteryOptimizer(batteries=[BATTERY], optimization_input=opt_input, two_stage=two_stage)
    result = optimizer.solve()
    charge = result.charge[scenario_idx, 0]
    discharge = result.discharge[scenario_idx, 0]
    pnl = mip_pnl(actual_prices=actual, charge=charge, discharge=discharge, degradation_cost_per_mwh=0.0)
    return pnl, result.solve_time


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


def main() -> dict:
    print("=" * 65)
    print("Experiment: Two-Stage MIP vs Deterministic MIP (3 folds, n=100)")
    print("=" * 65)

    data = load_market_data(DATA_PATH)
    print(f"Loaded {len(data)} rows\n")

    fold_starts = find_fold_starts(data)
    print(f"Folds: {len(fold_starts)}")
    for i, ts in enumerate(fold_starts, 1):
        print(f"  Fold {i}: {ts}")
    print()

    rows: list[dict] = []

    for fold_id, test_ts in enumerate(fold_starts, start=1):
        train_df = data.filter(pl.col("ds") < test_ts)
        if len(train_df) > TRAIN_DAYS * 24:
            train_df = train_df.tail(TRAIN_DAYS * 24)
        actual = data.filter(pl.col("ds") >= test_ts).head(HORIZON)["price"].to_numpy()

        print(f"\nFold {fold_id}: {test_ts} | train={len(train_df)} rows | actual={len(actual)} steps")

        # --- Strategy 1: MIP point forecast (q50 deterministic) ---
        try:
            point_model = MLForecastXGBoost(
                quantity_name="price",
                max_horizon=HORIZON,
                freq="1h",
                lags=_XGB_LAGS,
                rolling_windows=[24, 168],
                xgb_params=dict(_XGB_POINT_PARAMS),
                model_name_override="XGB-point(MSE,n=100)",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                point_model.fit(train_df)
            y_point = point_model.predict(horizon=HORIZON).get_point_forecast().to_numpy()
            opt_input_det = prices_to_single_scenario(y_point)
            pnl_det, st_det = run_mip(actual, opt_input_det, two_stage=False, scenario_idx=0)
            rows.append({"fold_id": fold_id, "fold_start": test_ts, "strategy": "det_mip_q50",
                         "pnl_eur": pnl_det, "solve_time_s": st_det, "status": "ok"})
            print(f"  [1] Det. MIP (q50):           PnL={pnl_det:,.2f} EUR  (solve={st_det:.2f}s)")
        except Exception as exc:
            print(f"  [1] Det. MIP FAILED: {exc}")
            rows.append({"fold_id": fold_id, "fold_start": test_ts, "strategy": "det_mip_q50",
                         "pnl_eur": np.nan, "solve_time_s": None, "status": "failed"})

        # --- Strategy 2: Two-stage MIP (q10/q50/q90, q50=scenario 1 recourse) ---
        try:
            q_model = MLForecastXGBoostMultiQuantile(
                quantity_name="price",
                quantiles=(0.10, 0.50, 0.90),
                max_horizon=HORIZON,
                freq="1h",
                lags=_XGB_LAGS,
                xgb_params=dict(_XGB_QUANTILE_PARAMS),
                rolling_windows=[24, 168],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                q_model.fit(train_df)
            q_result = q_model.predict(horizon=HORIZON)
            opt_input_3s = q_result.to_quantile_scenarios([0.10, 0.50, 0.90])

            # Two-stage with q50 recourse (scenario 1 = q50)
            pnl_ts_q50, st_ts = run_mip(actual, opt_input_3s, two_stage=True, scenario_idx=1)
            rows.append({"fold_id": fold_id, "fold_start": test_ts, "strategy": "two_stage_q50_recourse",
                         "pnl_eur": pnl_ts_q50, "solve_time_s": st_ts, "status": "ok"})
            print(f"  [2] Two-stage MIP (q50 rec.): PnL={pnl_ts_q50:,.2f} EUR  (solve={st_ts:.2f}s)")

            # Also run two-stage with q10 recourse (scenario 0, conservative) for comparison
            pnl_ts_q10, st_ts2 = run_mip(actual, opt_input_3s, two_stage=True, scenario_idx=0)
            rows.append({"fold_id": fold_id, "fold_start": test_ts, "strategy": "two_stage_q10_recourse",
                         "pnl_eur": pnl_ts_q10, "solve_time_s": st_ts2, "status": "ok"})
            print(f"  [3] Two-stage MIP (q10 rec.): PnL={pnl_ts_q10:,.2f} EUR  (solve={st_ts2:.2f}s)")

        except Exception as exc:
            import traceback
            print(f"  [2,3] Two-stage MIP FAILED: {exc}")
            traceback.print_exc()
            for strat in ["two_stage_q50_recourse", "two_stage_q10_recourse"]:
                rows.append({"fold_id": fold_id, "fold_start": test_ts, "strategy": strat,
                             "pnl_eur": np.nan, "solve_time_s": None, "status": "failed"})

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]

    summary = (
        ok.groupby("strategy", as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            total_pnl_eur=("pnl_eur", "sum"),
            mean_pnl=("pnl_eur", "mean"),
            std_pnl=("pnl_eur", "std"),
        )
        .sort_values("total_pnl_eur", ascending=False)
    )
    # Scale capture to 10-fold equivalent for comparison
    # 3 folds => per-fold mean extrapolated
    summary["capture_pct_per_fold_equiv"] = 100.0 * summary["mean_pnl"] * 10.0 / LOCKED_BASELINE_PERFECT
    summary["total_capture_pct"] = 100.0 * summary["total_pnl_eur"] / (LOCKED_BASELINE_PERFECT / 10.0 * summary["n_folds"])

    print("\n\n=== SUMMARY ===")
    print(f"Locked baseline (10-fold): {LOCKED_BASELINE_PNL:.2f} EUR ({LOCKED_BASELINE_CAPTURE:.2f}%)")
    print(f"Perfect PnL upper bound (10-fold): {LOCKED_BASELINE_PERFECT:.2f} EUR")
    print(f"Perfect PnL per fold (approx): {LOCKED_BASELINE_PERFECT/10:.2f} EUR")
    print()
    for _, row in summary.iterrows():
        cap = row["total_capture_pct"]
        print(f"  {row['strategy']}:")
        print(f"    Folds: {row['n_folds']}")
        print(f"    Total PnL: {row['total_pnl_eur']:.2f} EUR")
        print(f"    Capture %: {cap:.2f}%")
        print(f"    Mean/fold: {row['mean_pnl']:.2f} +/- {row['std_pnl']:.2f} EUR")
        print()

    pivot = ok.pivot_table(index="fold_id", columns="strategy", values="pnl_eur")
    print("=== PER-FOLD PnL ===")
    print(pivot.to_string())

    if "det_mip_q50" in pivot.columns and "two_stage_q50_recourse" in pivot.columns:
        delta = pivot["two_stage_q50_recourse"] - pivot["det_mip_q50"]
        print(f"\ntwo_stage_q50_recourse vs det_mip_q50: mean delta = {delta.mean():+.2f} EUR/fold "
              f"(wins {(delta > 0).sum()}/{len(delta)} folds)")

    return {"summary": summary, "fold_df": df, "pivot": pivot}


if __name__ == "__main__":
    main()
