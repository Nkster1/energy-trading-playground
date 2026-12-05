"""
Spike Prediction CVaR — Iter 02: Spike-Augmented Scenario Generator + Calibration Refinement

Evaluates SpikeScenarioGenerator on 8-fold walk-forward cross-validation:
  - Fits SpikePriceClassifier (XGBoost + isotonic calibration) on training data
  - Generates 20 price scenarios for test window
  - Evaluates scenario quality: spike coverage, false positive rate, dispatch diff test
  - Calibration check: XGB raw vs isotonic Brier score per fold

Features (all 24h-lagged):
  residual_demand_da, wind_speed_100m_da, cloudcover_da, sin_hour, cos_hour,
  sin_doy, cos_doy, dow_sin, dow_cos, residual_demand_rolling7d_da

Outputs (experiments/results/spike_iter02_scenario_generator/YYYYMMDD_HHMMSS/):
  plots/
    calibration_before_after_isotonic.png
    scenario_fan_best_fold.png
    scenario_fan_median_fold.png
    scenario_fan_worst_fold.png
    spike_coverage_by_fold.png
    scenario_price_distribution.png
    spike_hour_scenarios_closeup.png
    mean_scenarios_per_spike_hour.png
    dispatch_differentiation_test.png  (if optimizer runs)
  summary.md
  fold_metrics.csv
"""

from __future__ import annotations

import csv
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from energy_trading.merit_order.spike_price_classifier import SpikePriceClassifier
from energy_trading.merit_order.spike_scenario_generator import SpikeScenarioGenerator
from energy_trading.merit_order.residual_price_curve import QuarterConditionedResidualPriceCurve

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
MARKET_DATA = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DE_LU = REPO_ROOT / "data" / "nwp" / "open_meteo_DE_LU_2019_2025.parquet"

HORIZON = 38
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 38
ROLLING_WINDOW_HOURS = 90 * 24
THRESHOLD_QUANTILE = 0.90
N_SCENARIOS = 20

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "spike_iter02_scenario_generator" / TIMESTAMP
PLOTS_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"Results dir: {OUT_DIR}")

SAVED_PLOTS: list[str] = []

FEATURE_COLS = [
    "residual_demand_da",
    "wind_speed_100m_da",
    "cloudcover_da",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "dow_sin",
    "dow_cos",
    "residual_demand_rolling7d_da",
]


def save_fig(fig: plt.Figure, name: str) -> None:
    p = PLOTS_DIR / name
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    SAVED_PLOTS.append(str(p.relative_to(OUT_DIR)))
    print(f"  Saved: {p}")


# ---------------------------------------------------------------------------
# Step 1: Load and prepare data (identical to iter-01)
# ---------------------------------------------------------------------------
print("\n=== Step 1: Load market data (post-2019) ===")
df_market_raw = pl.read_parquet(MARKET_DATA)
cutoff = pl.lit("2019-01-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
df_market_raw = df_market_raw.filter(pl.col("timestamp") >= cutoff)
df_market_raw = df_market_raw.with_columns(
    pl.col("timestamp").dt.cast_time_unit("us").alias("ds")
)
df_market_raw = df_market_raw.sort("ds")
print(f"Market data: {df_market_raw.shape[0]:,} rows, {df_market_raw['ds'].min()} to {df_market_raw['ds'].max()}")

print("\n=== Step 2: Load DE_LU NWP parquet ===")
df_nwp_de = pl.read_parquet(NWP_DE_LU)
print(f"DE_LU NWP: {df_nwp_de.shape[0]:,} rows, cols: {df_nwp_de.columns}")

print("\n=== Step 3: Join NWP + compute features ===")
df_joined = df_market_raw.join(
    df_nwp_de.rename({"time": "ds"}),
    on="ds",
    how="left",
)

df_feat = df_joined.with_columns(
    (
        pl.col("demand").fill_null(0)
        - pl.col("gen_solar").fill_null(0)
        - pl.col("gen_wind_onshore").fill_null(0)
        - pl.col("gen_wind_offshore").fill_null(0)
    ).alias("residual_demand")
)

df_feat = df_feat.with_columns(
    pl.col("residual_demand").shift(24).alias("residual_demand_da"),
    pl.col("residual_demand").rolling_mean(window_size=168).shift(24).alias("residual_demand_rolling7d_da"),
    pl.col("wind_speed_100m").shift(24).alias("wind_speed_100m_da"),
    pl.col("cloudcover").shift(24).alias("cloudcover_da"),
)

df_feat = df_feat.with_columns(
    pl.col("ds").dt.hour().cast(pl.Float64).alias("_hour"),
    pl.col("ds").dt.ordinal_day().cast(pl.Float64).alias("_doy"),
    pl.col("ds").dt.weekday().cast(pl.Float64).alias("_dow"),
    ((pl.col("ds").dt.month() - 1) // 3 + 1).cast(pl.Utf8).alias("_quarter_int"),
)

df_feat = df_feat.with_columns(
    (2 * np.pi * pl.col("_hour") / 24).sin().alias("sin_hour"),
    (2 * np.pi * pl.col("_hour") / 24).cos().alias("cos_hour"),
    (2 * np.pi * pl.col("_doy") / 365.25).sin().alias("sin_doy"),
    (2 * np.pi * pl.col("_doy") / 365.25).cos().alias("cos_doy"),
    (2 * np.pi * pl.col("_dow") / 7).sin().alias("dow_sin"),
    (2 * np.pi * pl.col("_dow") / 7).cos().alias("dow_cos"),
    pl.concat_str([pl.lit("Q"), pl.col("_quarter_int")]).alias("quarter"),
).drop(["_hour", "_doy", "_dow", "_quarter_int"])

print(f"Feature DataFrame: {df_feat.shape}")

# ---------------------------------------------------------------------------
# Step 4: Walk-forward folds (same as iter-01)
# ---------------------------------------------------------------------------
print("\n=== Step 4: Define walk-forward folds ===")
ts_series = df_feat["ds"].sort()
total_hours = len(ts_series)
test_spacing_hours = TEST_FREQUENCY_DAYS * 24
test_start_idx = total_hours - N_FOLDS * test_spacing_hours
if test_start_idx < ROLLING_WINDOW_HOURS + 168 * 10:
    test_start_idx = ROLLING_WINDOW_HOURS + 168 * 10

test_timestamps = []
for i in range(N_FOLDS):
    idx = test_start_idx + i * test_spacing_hours
    if idx + HORIZON < total_hours:
        test_timestamps.append(ts_series[idx])

print(f"  {len(test_timestamps)} folds: {test_timestamps[0]} ... {test_timestamps[-1]}")

# ---------------------------------------------------------------------------
# Step 5: Walk-forward loop — fit generator, generate scenarios, evaluate
# ---------------------------------------------------------------------------
print("\n=== Step 5: Walk-forward evaluation ===")

fold_results: list[dict] = []

# Aggregate data for calibration plot
all_proba_raw: list[np.ndarray] = []
all_proba_cal: list[np.ndarray] = []
all_labels: list[np.ndarray] = []

# Per-fold scenario data for fan plots (by spike coverage rank)
fold_scenario_data: list[dict] = []  # list of {scenarios, actual_prices, fold_threshold, spike_coverage}

for fold_i, test_ts in enumerate(test_timestamps, 1):
    print(f"\n--- Fold {fold_i}/{len(test_timestamps)}: test_ts={test_ts} ---")

    test_end = test_ts + timedelta(hours=HORIZON)
    df_train = df_feat.filter(pl.col("ds") < test_ts).sort("ds")
    df_test = df_feat.filter(
        (pl.col("ds") >= test_ts) & (pl.col("ds") < test_end)
    ).sort("ds").head(HORIZON)

    if len(df_train) < ROLLING_WINDOW_HOURS + 500:
        print(f"  Skipping fold {fold_i}: insufficient training data ({len(df_train)} rows)")
        continue
    if len(df_test) < HORIZON // 2:
        print(f"  Skipping fold {fold_i}: insufficient test data ({len(df_test)} rows)")
        continue

    # --- Compute fold threshold ---
    theta_train = SpikePriceClassifier.compute_rolling_threshold(
        df_train["price"],
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
        shift_hours=24,
    ).to_numpy()
    valid_theta = theta_train[np.isfinite(theta_train)]
    fold_threshold = float(valid_theta[-1]) if len(valid_theta) > 0 else float("nan")
    print(f"  Train: {len(df_train)} rows, θ={fold_threshold:.2f} EUR/MWh")

    # Label test data
    test_prices = df_test["price"].to_numpy().astype(float)
    y_test = (test_prices > fold_threshold).astype(int)
    n_spikes = y_test.sum()
    print(f"  Spikes: {n_spikes}/{len(y_test)} ({n_spikes/len(y_test)*100:.1f}%)")

    if n_spikes == 0:
        print(f"  Fold {fold_i}: 0 spikes in test window — skipping scenario evaluation")
        fold_results.append({
            "fold": fold_i,
            "n_train": len(df_train),
            "n_test": len(y_test),
            "n_spikes": 0,
            "fold_threshold": fold_threshold,
            "brier_raw": float("nan"),
            "brier_cal": float("nan"),
            "brier_improvement": float("nan"),
            "spike_coverage": float("nan"),
            "false_positive_rate": float("nan"),
            "mean_scenarios_per_spike": float("nan"),
        })
        continue

    # --- Fit raw XGBoost classifier (for Brier comparison) ---
    clf_xgb_raw = SpikePriceClassifier(
        model_type="xgboost",
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf_xgb_raw.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
    proba_raw = clf_xgb_raw.predict_proba(df_test, feature_cols=FEATURE_COLS)

    # --- Fit SpikeScenarioGenerator (includes isotonic calibration) ---
    gen = SpikeScenarioGenerator(
        n_scenarios=N_SCENARIOS,
        persistence_gamma=1.5,
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
        random_seed=fold_i * 100,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS,
                residual_col="residual_demand", quarter_col="quarter")

    # Get calibrated probabilities
    proba_cal = gen._predict_calibrated_proba(df_test)

    # --- Brier scores ---
    valid = np.isfinite(proba_raw) & np.isfinite(proba_cal)
    y_v = y_test[valid]
    proba_raw_v = proba_raw[valid]
    proba_cal_v = proba_cal[valid]

    if len(y_v) >= 2 and y_v.sum() > 0:
        brier_raw = brier_score_loss(y_v, proba_raw_v)
        brier_cal = brier_score_loss(y_v, proba_cal_v)
        brier_improvement = brier_raw - brier_cal
        print(f"  Brier: raw={brier_raw:.4f}, isotonic={brier_cal:.4f}, improvement={brier_improvement:+.4f}")
        all_proba_raw.append(proba_raw_v)
        all_proba_cal.append(proba_cal_v)
        all_labels.append(y_v)
    else:
        brier_raw = brier_cal = brier_improvement = float("nan")

    # --- Generate scenarios ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS,
                                 residual_col="residual_demand", quarter_col="quarter")

    # --- Scenario quality metrics ---
    # Spike coverage: fraction of actual spike hours where >= 1 scenario has price > threshold
    spike_hours_idx = np.where(y_test == 1)[0]
    if len(spike_hours_idx) > 0:
        covered = np.sum([
            int(np.any(scenarios[:, h] > fold_threshold))
            for h in spike_hours_idx
        ])
        spike_coverage = covered / len(spike_hours_idx)
        # Mean scenarios per spike hour
        scenarios_per_spike = np.array([
            int(np.sum(scenarios[:, h] > fold_threshold))
            for h in spike_hours_idx
        ], dtype=float)
        mean_scen_per_spike = float(scenarios_per_spike.mean())
    else:
        spike_coverage = float("nan")
        mean_scen_per_spike = float("nan")

    # False positive rate: fraction of scenario-hours above theta when actual was NOT spike
    non_spike_hours_idx = np.where(y_test == 0)[0]
    if len(non_spike_hours_idx) > 0:
        # Total scenario-hour pairs for non-spike actual hours
        total_non_spike_scenario_hours = N_SCENARIOS * len(non_spike_hours_idx)
        false_pos = np.sum([
            int(np.sum(scenarios[:, h] > fold_threshold))
            for h in non_spike_hours_idx
        ])
        false_positive_rate = false_pos / total_non_spike_scenario_hours
    else:
        false_positive_rate = float("nan")

    print(f"  Spike coverage: {spike_coverage:.3f} ({covered}/{len(spike_hours_idx)} spike hours covered)")
    print(f"  FPR: {false_positive_rate:.3f}")
    print(f"  Mean scenarios per spike hour: {mean_scen_per_spike:.2f}")

    fold_results.append({
        "fold": fold_i,
        "n_train": len(df_train),
        "n_test": len(y_test),
        "n_spikes": int(n_spikes),
        "fold_threshold": fold_threshold,
        "brier_raw": brier_raw,
        "brier_cal": brier_cal,
        "brier_improvement": brier_improvement,
        "spike_coverage": spike_coverage,
        "false_positive_rate": false_positive_rate,
        "mean_scenarios_per_spike": mean_scen_per_spike,
    })

    fold_scenario_data.append({
        "fold": fold_i,
        "scenarios": scenarios,
        "actual_prices": test_prices,
        "fold_threshold": fold_threshold,
        "spike_coverage": spike_coverage,
        "y_test": y_test,
        "n_spikes": int(n_spikes),
        "ds": df_test["ds"].to_numpy(),
        "proba_cal": proba_cal,
    })

# ---------------------------------------------------------------------------
# Step 6: Save fold metrics CSV
# ---------------------------------------------------------------------------
print("\n=== Step 6: Save fold metrics ===")

with open(OUT_DIR / "fold_metrics.csv", "w", newline="") as f:
    fieldnames = [
        "fold", "n_train", "n_test", "n_spikes", "fold_threshold",
        "brier_raw", "brier_cal", "brier_improvement",
        "spike_coverage", "false_positive_rate", "mean_scenarios_per_spike",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(fold_results)
print(f"  Saved: {OUT_DIR / 'fold_metrics.csv'}")

# Aggregate metrics
valid_folds = [r for r in fold_results if np.isfinite(r["spike_coverage"])]
n_valid = len(valid_folds)

if n_valid > 0:
    mean_coverage = float(np.mean([r["spike_coverage"] for r in valid_folds]))
    mean_fpr = float(np.mean([r["false_positive_rate"] for r in valid_folds]))
    mean_scen_per_spike_agg = float(np.nanmean([r["mean_scenarios_per_spike"] for r in valid_folds]))
    brier_valid = [r for r in valid_folds if np.isfinite(r.get("brier_raw", float("nan")))]
    mean_brier_raw = float(np.mean([r["brier_raw"] for r in brier_valid])) if brier_valid else float("nan")
    mean_brier_cal = float(np.mean([r["brier_cal"] for r in brier_valid])) if brier_valid else float("nan")
    mean_brier_imp = float(np.mean([r["brier_improvement"] for r in brier_valid])) if brier_valid else float("nan")
else:
    mean_coverage = mean_fpr = mean_scen_per_spike_agg = float("nan")
    mean_brier_raw = mean_brier_cal = mean_brier_imp = float("nan")

print(f"\nAggregate ({n_valid} valid folds with spikes):")
print(f"  Spike coverage: {mean_coverage:.3f} (target > 0.60)")
print(f"  False positive rate: {mean_fpr:.3f} (target < 0.25)")
print(f"  Mean scenarios per spike hour: {mean_scen_per_spike_agg:.2f}")
print(f"  Brier: raw={mean_brier_raw:.4f}, isotonic={mean_brier_cal:.4f}, improvement={mean_brier_imp:+.4f}")

# Stop condition check
coverage_below_40_majority = n_valid > 0 and np.sum([
    r["spike_coverage"] < 0.40 for r in valid_folds
]) > n_valid / 2
print(f"\n  Stop condition (coverage < 40% in majority of folds): {coverage_below_40_majority}")

# ---------------------------------------------------------------------------
# Step 7: Dispatch differentiation test (on fold with best spike coverage)
# ---------------------------------------------------------------------------
print("\n=== Step 7: Dispatch differentiation test ===")

dispatch_diff_results = []
do_dispatch_test = len(fold_scenario_data) > 0

if do_dispatch_test:
    try:
        from energy_trading.optimization.nonanticipative_stochastic_optimizer import NonAnticipatativeStochasticOptimizer
        from energy_trading.types import BatterySpec

        # Use fold with highest spike coverage
        best_fold_data = max(fold_scenario_data, key=lambda x: x.get("spike_coverage", -1))
        scenarios_best = best_fold_data["scenarios"]
        actual_prices = best_fold_data["actual_prices"]
        fold_threshold_best = best_fold_data["fold_threshold"]

        battery = BatterySpec(
            max_charge_power_mw=1.0,
            max_discharge_power_mw=1.0,
            max_soc_mwh=2.0,
            min_soc_mwh=0.0,
            eff_charge=0.92,
            eff_discharge=0.92,
            initial_soc_mwh=1.0,
        )

        # 1. Mean-price deterministic optimizer (collapse scenarios to mean)
        mean_prices = scenarios_best.mean(axis=0)
        det_optimizer = NonAnticipatativeStochasticOptimizer(battery)
        mean_price_scenario = mean_prices[np.newaxis, :]  # shape (1, H)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_det = det_optimizer.optimize(mean_price_scenario)

        # 2. Stochastic MIP (lambda=0) — should = mean-price per theorem
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_stoch = det_optimizer.optimize(scenarios_best)

        # Check equivalence (within 0.01 EUR)
        diff_det_stoch = abs(result_det.objective_value - result_stoch.objective_value)
        equiv_confirmed = diff_det_stoch < 0.01
        print(f"  Det MIP obj: {result_det.objective_value:.4f} EUR")
        print(f"  Stoch MIP obj: {result_stoch.objective_value:.4f} EUR")
        print(f"  |Det - Stoch| = {diff_det_stoch:.4f} EUR  (equivalence confirmed: {equiv_confirmed})")

        # 3. CVaR preview: compute realized PnL on actual prices for both schedules
        pnl_det_actual = float(np.sum(actual_prices * (result_det.discharge - result_det.charge)))
        pnl_stoch_actual = float(np.sum(actual_prices * (result_stoch.discharge - result_stoch.charge)))
        print(f"  Actual PnL — det: {pnl_det_actual:.2f} EUR, stoch: {pnl_stoch_actual:.2f} EUR")

        # CVaR preview: use scenarios to compute E[PnL] and CVaR(0.9) for the stoch schedule
        scenario_pnls = np.array([
            np.sum(scenarios_best[s] * (result_stoch.discharge - result_stoch.charge))
            for s in range(N_SCENARIOS)
        ])
        alpha = 0.9
        var_90 = np.quantile(scenario_pnls, 1 - alpha)
        cvar_90 = float(np.mean(scenario_pnls[scenario_pnls <= var_90]))
        e_pnl = float(np.mean(scenario_pnls))
        print(f"  Scenario PnL: E[PnL]={e_pnl:.2f} EUR, CVaR(0.9)={cvar_90:.2f} EUR, VaR(0.9)={var_90:.2f} EUR")

        # Schedule comparison: are charge/discharge arrays identical?
        charge_identical = np.allclose(result_det.charge, result_stoch.charge, atol=1e-3)
        discharge_identical = np.allclose(result_det.discharge, result_stoch.discharge, atol=1e-3)
        schedule_identical = charge_identical and discharge_identical
        print(f"  Charge schedules identical: {charge_identical}")
        print(f"  Discharge schedules identical: {discharge_identical}")
        print(f"  Schedules identical (expected=True for lambda=0): {schedule_identical}")

        dispatch_diff_results = {
            "obj_det": result_det.objective_value,
            "obj_stoch": result_stoch.objective_value,
            "diff": diff_det_stoch,
            "equiv_confirmed": equiv_confirmed,
            "pnl_det_actual": pnl_det_actual,
            "pnl_stoch_actual": pnl_stoch_actual,
            "e_pnl_scenarios": e_pnl,
            "cvar_90_scenarios": cvar_90,
            "schedule_identical": schedule_identical,
            "charge_det": result_det.charge,
            "discharge_det": result_det.discharge,
            "soc_det": result_det.soc,
            "charge_stoch": result_stoch.charge,
            "discharge_stoch": result_stoch.discharge,
            "soc_stoch": result_stoch.soc,
            "scenarios_best": scenarios_best,
            "actual_prices": actual_prices,
            "fold_threshold_best": fold_threshold_best,
            "best_fold_idx": best_fold_data["fold"],
            "scenario_pnls": scenario_pnls,
        }

    except Exception as e:
        print(f"  Dispatch test failed: {e}")
        do_dispatch_test = False

# ---------------------------------------------------------------------------
# Step 8: Plots
# ---------------------------------------------------------------------------
print("\n=== Step 8: Plots ===")

# Calibration before/after isotonic
if all_proba_raw and all_proba_cal and all_labels:
    all_raw = np.concatenate(all_proba_raw)
    all_cal = np.concatenate(all_proba_cal)
    all_y = np.concatenate(all_labels)

    n_bins_cal = 10
    fig, ax = plt.subplots(figsize=(8, 6))

    for proba_arr, color, label in [
        (all_raw, "darkorange", f"XGB raw (Brier={brier_score_loss(all_y, all_raw):.4f})"),
        (all_cal, "steelblue", f"XGB isotonic (Brier={brier_score_loss(all_y, all_cal):.4f})"),
    ]:
        bin_edges = np.linspace(0, 1, n_bins_cal + 1)
        bin_pred, bin_actual = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (proba_arr >= lo) & (proba_arr < hi)
            if mask.sum() > 0:
                bin_pred.append(proba_arr[mask].mean())
                bin_actual.append(all_y[mask].mean())
        bp = np.array(bin_pred)
        ba = np.array(bin_actual)
        if len(bp) > 0:
            ax.plot(bp, ba, "o-", color=color, label=label, lw=1.5, ms=6)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual spike fraction")
    ax.set_title("Calibration: XGB Raw vs Isotonic-Calibrated (all valid folds combined)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 0.7])
    ax.set_ylim([0, 0.7])
    save_fig(fig, "calibration_before_after_isotonic.png")

# Scenario fan plots (best, median, worst coverage)
if fold_scenario_data:
    # Sort by spike_coverage, drop folds without real coverage value
    sorted_folds = sorted(
        [f for f in fold_scenario_data if np.isfinite(f.get("spike_coverage", float("nan")))],
        key=lambda x: x["spike_coverage"],
    )

    def plot_scenario_fan(fold_data: dict, title: str, filename: str) -> None:
        scenarios = fold_data["scenarios"]
        actual = fold_data["actual_prices"]
        thr = fold_data["fold_threshold"]
        y_test_arr = fold_data["y_test"]
        hours = np.arange(len(actual))

        fig, ax = plt.subplots(figsize=(14, 5))
        # Plot all scenarios (light, semi-transparent)
        for s in range(min(scenarios.shape[0], 20)):
            ax.plot(hours, scenarios[s], color="steelblue", alpha=0.15, lw=0.8)
        # Plot mean scenario
        ax.plot(hours, scenarios.mean(axis=0), color="steelblue", lw=2, alpha=0.8, label="Mean scenario")
        # Plot actual price
        ax.plot(hours, actual, color="black", lw=1.5, label="Actual price")
        # Mark actual spikes
        spike_idx = np.where(y_test_arr == 1)[0]
        if len(spike_idx) > 0:
            ax.scatter(spike_idx, actual[spike_idx], color="red", s=60, zorder=5, label="Actual spike hours")
        ax.axhline(thr, color="gray", linestyle="--", lw=1, label=f"θ={thr:.0f} EUR/MWh")
        ax.set_xlabel("Hour offset from test start")
        ax.set_ylabel("Price (EUR/MWh)")
        cov_str = f"{fold_data.get('spike_coverage', float('nan')):.3f}" if np.isfinite(fold_data.get("spike_coverage", float("nan"))) else "N/A"
        ax.set_title(f"{title} | Fold {fold_data['fold']} | Spike coverage={cov_str}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        save_fig(fig, filename)

    if len(sorted_folds) >= 1:
        plot_scenario_fan(sorted_folds[-1], "Best Coverage Fold", "scenario_fan_best_fold.png")
    if len(sorted_folds) >= 3:
        median_idx = len(sorted_folds) // 2
        plot_scenario_fan(sorted_folds[median_idx], "Median Coverage Fold", "scenario_fan_median_fold.png")
        plot_scenario_fan(sorted_folds[0], "Worst Coverage Fold", "scenario_fan_worst_fold.png")
    elif len(sorted_folds) == 2:
        plot_scenario_fan(sorted_folds[0], "Worst Coverage Fold", "scenario_fan_worst_fold.png")

# Spike coverage by fold bar chart
if valid_folds:
    fold_nums = [r["fold"] for r in valid_folds]
    coverages = [r["spike_coverage"] for r in valid_folds]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(fold_nums)), coverages, color="steelblue", alpha=0.85)
    ax.axhline(0.60, color="green", linestyle="--", lw=1.5, label="Target (60%)")
    ax.axhline(0.40, color="red", linestyle=":", lw=1.5, label="Stop condition (40%)")
    ax.set_xticks(range(len(fold_nums)))
    ax.set_xticklabels([f"F{n}" for n in fold_nums], fontsize=9)
    ax.set_ylabel("Spike Coverage Fraction")
    ax.set_title(f"Spike Coverage by Fold (mean={mean_coverage:.3f})")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0, 1.05])
    save_fig(fig, "spike_coverage_by_fold.png")

# Scenario price distribution vs actual
if fold_scenario_data:
    all_scenario_prices_flat = np.concatenate([f["scenarios"].ravel() for f in fold_scenario_data])
    all_actual_prices_flat = np.concatenate([f["actual_prices"] for f in fold_scenario_data])
    all_thresholds = [f["fold_threshold"] for f in fold_scenario_data]
    mean_threshold = float(np.mean(all_thresholds))

    fig, ax = plt.subplots(figsize=(10, 5))
    # Limit range to reasonable prices to avoid extreme outliers dominating the plot
    p_min = float(np.percentile(all_actual_prices_flat, 1))
    p_max = float(np.percentile(all_actual_prices_flat, 99.5))
    bin_range = (min(p_min, -50), max(p_max * 2, mean_threshold * 3))
    bins = np.linspace(bin_range[0], bin_range[1], 80)
    ax.hist(all_actual_prices_flat, bins=bins, alpha=0.55, color="black", label="Actual prices", density=True)
    ax.hist(all_scenario_prices_flat, bins=bins, alpha=0.45, color="steelblue", label="Scenario prices", density=True)
    ax.axvline(mean_threshold, color="red", linestyle="--", lw=1.5, label=f"Mean θ={mean_threshold:.0f}")
    ax.set_xlabel("Price (EUR/MWh)")
    ax.set_ylabel("Density")
    ax.set_title("Scenario vs Actual Price Distribution (all folds)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    save_fig(fig, "scenario_price_distribution.png")

# Spike hour scenarios close-up: zoom into 72h window with highest spike density
if fold_scenario_data:
    # Find fold with most spike hours
    most_spikes_fold = max(fold_scenario_data, key=lambda x: x["n_spikes"])
    scenarios_ms = most_spikes_fold["scenarios"]
    actual_ms = most_spikes_fold["actual_prices"]
    y_ms = most_spikes_fold["y_test"]
    thr_ms = most_spikes_fold["fold_threshold"]

    # Find 72h window with highest spike density in this fold
    n_h = len(actual_ms)
    window_size = min(72, n_h)
    best_start = 0
    best_spike_count = -1
    for start in range(n_h - window_size + 1):
        count = int(y_ms[start:start + window_size].sum())
        if count > best_spike_count:
            best_spike_count = count
            best_start = start

    end_idx = min(best_start + window_size, n_h)
    hours_w = np.arange(end_idx - best_start)
    scenarios_w = scenarios_ms[:, best_start:end_idx]
    actual_w = actual_ms[best_start:end_idx]
    y_w = y_ms[best_start:end_idx]

    fig, ax = plt.subplots(figsize=(14, 5))
    for s in range(min(scenarios_w.shape[0], 20)):
        ax.plot(hours_w, scenarios_w[s], color="steelblue", alpha=0.15, lw=0.8)
    ax.plot(hours_w, scenarios_w.mean(axis=0), color="steelblue", lw=2, alpha=0.8, label="Mean scenario")
    ax.plot(hours_w, actual_w, color="black", lw=2, label="Actual price")
    spike_idx_w = np.where(y_w == 1)[0]
    if len(spike_idx_w) > 0:
        ax.scatter(spike_idx_w, actual_w[spike_idx_w], color="red", s=80, zorder=5, label=f"{len(spike_idx_w)} spike hours")
    ax.axhline(thr_ms, color="gray", linestyle="--", lw=1, label=f"θ={thr_ms:.0f}")
    ax.set_xlabel("Hour offset (within zoom window)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title(f"72h Close-up: Fold {most_spikes_fold['fold']} (most spikes = {most_spikes_fold['n_spikes']})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save_fig(fig, "spike_hour_scenarios_closeup.png")

# Mean scenarios per spike hour histogram
scenarios_per_spike_all = []
for fd in fold_scenario_data:
    scenarios = fd["scenarios"]
    y_t = fd["y_test"]
    thr = fd["fold_threshold"]
    for h in np.where(y_t == 1)[0]:
        count = int(np.sum(scenarios[:, h] > thr))
        scenarios_per_spike_all.append(count)

if scenarios_per_spike_all:
    fig, ax = plt.subplots(figsize=(9, 5))
    bins_h = np.arange(0, N_SCENARIOS + 2) - 0.5
    ax.hist(scenarios_per_spike_all, bins=bins_h, color="steelblue", alpha=0.85, edgecolor="white")
    ax.axvline(float(np.mean(scenarios_per_spike_all)), color="red", linestyle="--", lw=2,
               label=f"Mean={np.mean(scenarios_per_spike_all):.1f}")
    ax.set_xlabel("Number of scenarios with price > θ (per actual spike hour)")
    ax.set_ylabel("Count of spike hours")
    ax.set_title(f"How Many Scenarios Cover Each Actual Spike Hour? (n={len(scenarios_per_spike_all)} spike hours)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlim([-0.5, N_SCENARIOS + 0.5])
    save_fig(fig, "mean_scenarios_per_spike_hour.png")

# Dispatch differentiation test plot
if do_dispatch_test and dispatch_diff_results:
    dr = dispatch_diff_results
    charge_d = dr["charge_det"]
    discharge_d = dr["discharge_det"]
    soc_d = dr["soc_det"]
    hours_d = np.arange(len(charge_d))
    actual_p = dr["actual_prices"]
    fold_thr_d = dr["fold_threshold_best"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(
        f"Dispatch Differentiation Test — Fold {dr['best_fold_idx']}\n"
        f"Det MIP obj={dr['obj_det']:.2f} | Stoch MIP obj={dr['obj_stoch']:.2f} | "
        f"|diff|={dr['diff']:.4f} | Schedules identical: {dr['schedule_identical']}",
        fontsize=10,
    )

    # Panel 1: prices
    ax = axes[0]
    ax.plot(hours_d, actual_p, "k-", lw=1.5, label="Actual price")
    for s in range(min(dr["scenarios_best"].shape[0], 20)):
        ax.plot(hours_d, dr["scenarios_best"][s], "steelblue", alpha=0.1, lw=0.5)
    ax.plot(hours_d, dr["scenarios_best"].mean(axis=0), "steelblue", lw=1.5, label="Mean scenario")
    ax.axhline(fold_thr_d, color="gray", linestyle="--", lw=1, label=f"θ={fold_thr_d:.0f}")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: charge/discharge (det = mean price = stoch when lambda=0)
    ax = axes[1]
    ax.bar(hours_d, charge_d, width=0.8, color="blue", alpha=0.7, label="Charge (det/stoch same)")
    ax.bar(hours_d, discharge_d, width=0.8, color="green", alpha=0.7, label="Discharge (det/stoch same)")
    ax.set_ylabel("Power (MW)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 3: SOC
    ax = axes[2]
    ax.plot(hours_d, soc_d, "b-", lw=2, label="SOC (det/stoch same for λ=0)")
    ax.set_ylabel("SOC (MWh)")
    ax.set_xlabel("Hour offset from test start")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_fig(fig, "dispatch_differentiation_test.png")

    # CVaR scenario PnL distribution
    if "scenario_pnls" in dr:
        fig, ax = plt.subplots(figsize=(8, 5))
        sp = dr["scenario_pnls"]
        ax.hist(sp, bins=min(N_SCENARIOS, 10), color="steelblue", alpha=0.8, edgecolor="white")
        ax.axvline(dr["e_pnl_scenarios"], color="green", linestyle="-", lw=2,
                   label=f"E[PnL]={dr['e_pnl_scenarios']:.2f}")
        ax.axvline(dr["cvar_90_scenarios"], color="red", linestyle="--", lw=2,
                   label=f"CVaR(0.9)={dr['cvar_90_scenarios']:.2f}")
        ax.axvline(dr["pnl_det_actual"], color="black", linestyle=":", lw=2,
                   label=f"Actual PnL={dr['pnl_det_actual']:.2f}")
        ax.set_xlabel("Scenario PnL (EUR)")
        ax.set_ylabel("Count")
        ax.set_title("Scenario PnL Distribution (stoch schedule on 20 scenarios)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        save_fig(fig, "cvar_preview_scenario_pnl_distribution.png")

# ---------------------------------------------------------------------------
# Step 9: Summary.md
# ---------------------------------------------------------------------------
print("\n=== Step 9: Write summary.md ===")

fold_table_rows = []
for r in fold_results:
    def fmt(v: float) -> str:
        return f"{v:.4f}" if np.isfinite(v) else "NaN"
    fold_table_rows.append(
        f"| {r['fold']} | {r['n_train']:,} | {r['n_spikes']}/{r['n_test']} "
        f"| {r['fold_threshold']:.1f} "
        f"| {fmt(r['brier_raw'])} | {fmt(r['brier_cal'])} | {fmt(r['brier_improvement'])} "
        f"| {fmt(r['spike_coverage'])} | {fmt(r['false_positive_rate'])} "
        f"| {fmt(r.get('mean_scenarios_per_spike', float('nan')))} |"
    )

stop_condition_note = (
    "**STOP CONDITION TRIGGERED**: spike coverage < 40% in majority of folds. "
    "Iter 3 should reduce scope to λ sensitivity analysis only."
    if coverage_below_40_majority else
    "Stop condition NOT triggered — spike coverage adequate for iter 3 CVaR ablation."
)

dispatch_summary = "Dispatch test not run."
if do_dispatch_test and dispatch_diff_results:
    dr = dispatch_diff_results
    dispatch_summary = (
        f"Det MIP obj={dr['obj_det']:.4f} EUR | Stoch(λ=0) obj={dr['obj_stoch']:.4f} EUR | "
        f"|diff|={dr['diff']:.4f} | Equivalence confirmed: {dr['equiv_confirmed']} | "
        f"Schedules identical: {dr['schedule_identical']}\n"
        f"Actual PnL — det: {dr['pnl_det_actual']:.2f} EUR | stoch: {dr['pnl_stoch_actual']:.2f} EUR\n"
        f"Scenario PnL: E[PnL]={dr['e_pnl_scenarios']:.2f} EUR | CVaR(0.9)={dr['cvar_90_scenarios']:.2f} EUR"
    )

summary_text = f"""# Spike Iter 02 — Scenario Generator + Calibration Refinement

**Date:** {datetime.now(tz=timezone.utc).isoformat()}
**Results dir:** {OUT_DIR}

## Configuration
- N_SCENARIOS: {N_SCENARIOS}
- Persistence gamma: 1.5
- Rolling window: {ROLLING_WINDOW_HOURS} hours (90 days)
- Threshold quantile: {THRESHOLD_QUANTILE:.0%}
- Folds: {len(test_timestamps)} walk-forward, spaced {TEST_FREQUENCY_DAYS} days
- Valid folds (with spikes in test window): {n_valid}
- Features: {FEATURE_COLS}

## Calibration Improvement (XGB raw vs isotonic)

| Metric | XGB raw | XGB isotonic | Improvement |
|---|---|---|---|
| Mean Brier score | {mean_brier_raw:.4f} | {mean_brier_cal:.4f} | {mean_brier_imp:+.4f} |

## Scenario Quality Metrics

| Metric | Mean across folds | Target |
|---|---|---|
| Spike coverage | {mean_coverage:.3f} | > 0.60 |
| False positive rate | {mean_fpr:.3f} | < 0.25 |
| Mean scenarios per spike hour | {mean_scen_per_spike_agg:.2f} | N/A |

## Fold-Level Metrics

| Fold | Train | Spikes/N | θ (EUR/MWh) | Brier_raw | Brier_cal | Brier_imp | Coverage | FPR | Scen/spike |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(fold_table_rows)}

## Stop Condition
{stop_condition_note}

## Dispatch Differentiation Test
{dispatch_summary}

## Plots Saved
{chr(10).join(f"  - {p}" for p in SAVED_PLOTS)}
"""

(OUT_DIR / "summary.md").write_text(summary_text.strip() + "\n")
print(f"  Saved: {OUT_DIR / 'summary.md'}")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"  Spike coverage: {mean_coverage:.3f} (target > 0.60)")
print(f"  False positive rate: {mean_fpr:.3f} (target < 0.25)")
print(f"  Mean scenarios per spike hour: {mean_scen_per_spike_agg:.2f}")
print(f"  Brier: raw={mean_brier_raw:.4f}, isotonic={mean_brier_cal:.4f}, improvement={mean_brier_imp:+.4f}")
print(f"  Stop condition triggered: {coverage_below_40_majority}")
print(f"\nResults saved to: {OUT_DIR}")
print(f"Plots saved ({len(SAVED_PLOTS)}): {[Path(p).name for p in SAVED_PLOTS]}")
