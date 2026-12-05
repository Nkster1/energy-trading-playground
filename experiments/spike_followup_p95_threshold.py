"""
Spike Prediction CVaR — Follow-up: p95 Threshold Experiment

Tightens the spike threshold from p90 to p95, reducing the positive class from ~10% to ~5%.
This targets the 21% FPR root cause from iter 3: fewer spike hours flagged → fewer false
positives → less over-hedging by CVaR.

Runs identical 8-fold walk-forward with:
  - SpikeScenarioGenerator(threshold_quantile=0.95)
  - 4 variants: Stoch λ=0, CVaR λ=0.05, CVaR λ=0.1, CVaR λ=0.2
  - λ sensitivity sweep {0, 0.05, 0.1, 0.2, 0.3} on 3 representative folds
  - FPR vs coverage comparison to p90 baseline (FPR=21%, coverage=91.7%)

Key comparison targets:
  - p95 FPR vs p90 FPR (21%) — does it drop below 10%?
  - p95 spike coverage vs p90 coverage (91.7%) — how much recall was sacrificed?
  - p95 CVaR best PnL capture vs p90 CVaR best (44.11%)
  - p95 CVaR best PnL capture vs p90 stochastic λ=0 (53.32%)
  - Does any p95 variant beat 90.76% current best?

Outputs (experiments/results/spike_followup_p95_threshold/YYYYMMDD_HHMMSS/):
  plots/
    fpr_coverage_comparison_p90_vs_p95.png
    pnl_capture_comparison.png
    cumulative_pnl_all_variants.png
    lambda_sensitivity_p95.png
    dispatch_schedule_spike_fold.png
    spike_probability_profile_p95.png
  fold_results.csv
  summary.md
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

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from energy_trading.merit_order.spike_price_classifier import SpikePriceClassifier
from energy_trading.merit_order.spike_scenario_generator import SpikeScenarioGenerator
from energy_trading.optimization.nonanticipative_stochastic_optimizer import NonAnticipatativeStochasticOptimizer
from energy_trading.optimization.cvar_battery_optimizer import CVaRBatteryOptimizer
from energy_trading.evaluation.pnl import mip_pnl, greedy_pnl
from energy_trading.types import BatterySpec

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
MARKET_DATA = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DE_LU = REPO_ROOT / "data" / "nwp" / "open_meteo_DE_LU_2019_2025.parquet"

HORIZON = 38
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 38
ROLLING_WINDOW_HOURS = 90 * 24
THRESHOLD_QUANTILE_P95 = 0.95   # <— tighter threshold (p95 vs p90)
THRESHOLD_QUANTILE_P90 = 0.90   # p90 baseline for comparison
N_SCENARIOS = 20
TRADING_FRACTION = 0.33

# Evaluation constants (from autoresearch.md)
PERFECT_PNL = 3210.39   # EUR (100% capture)
LOCKED_BASELINE_PCT = 85.76
LOCKED_BASELINE_EUR = 2764.56
CURRENT_BEST_PCT = 90.76

# p90 baseline values from iter 2/3 for comparison plots
P90_FPR = 21.0       # percent
P90_COVERAGE = 91.7  # percent
P90_CVAR_BEST_PCT = 44.11  # CVaR λ=0.1 total capture
P90_STOCH_PCT = 53.32       # Stoch λ=0 total capture

# Battery spec (same as iter03)
BATTERY = BatterySpec(
    name="spike_p95_battery",
    capacity_mwh=2.0,
    initial_soc_mwh=1.0,
    max_charge_power_mw=1.0,
    max_discharge_power_mw=1.0,
    eff_charge=0.92,
    eff_discharge=0.92,
    min_soc_mwh=0.0,
    max_soc_mwh=2.0,
)

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "spike_followup_p95_threshold" / TIMESTAMP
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

VARIANT_NAMES = [
    "Stoch λ=0",
    "CVaR λ=0.05",
    "CVaR λ=0.1",
    "CVaR λ=0.2",
]
LAMBDA_VALUES = [0.0, 0.05, 0.1, 0.2]

LAMBDA_SWEEP = [0.0, 0.05, 0.1, 0.2, 0.3]
SWEEP_FOLD_INDICES = [2, 4, 6]  # folds 3, 5, 7 (representative, same as iter03)


def save_fig(fig: plt.Figure, name: str) -> None:
    p = PLOTS_DIR / name
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    SAVED_PLOTS.append(str(p.relative_to(OUT_DIR)))
    print(f"  Saved: {p}")


def perfect_pnl_for_window(actual_prices: np.ndarray) -> float:
    return greedy_pnl(
        actual_prices=actual_prices,
        forecast_prices=actual_prices,
        battery=BATTERY,
        trading_fraction=TRADING_FRACTION,
    )


# ---------------------------------------------------------------------------
# Step 1: Load and prepare data (identical to iter02/03)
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
print(f"DE_LU NWP: {df_nwp_de.shape[0]:,} rows")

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
# Step 4: Walk-forward folds (same as iter02/03)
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
# Step 5: Lambda sensitivity sweep on 3 representative folds (p95 threshold)
# ---------------------------------------------------------------------------
print("\n=== Step 5: Lambda sensitivity sweep (3 representative folds, p95) ===")

lambda_sweep_results: dict[int, list[float]] = {idx: [] for idx in SWEEP_FOLD_INDICES}

for fold_idx in SWEEP_FOLD_INDICES:
    if fold_idx >= len(test_timestamps):
        lambda_sweep_results[fold_idx] = [float("nan")] * len(LAMBDA_SWEEP)
        continue

    test_ts = test_timestamps[fold_idx]
    test_end = test_ts + timedelta(hours=HORIZON)
    df_train = df_feat.filter(pl.col("ds") < test_ts).sort("ds")
    df_test = df_feat.filter(
        (pl.col("ds") >= test_ts) & (pl.col("ds") < test_end)
    ).sort("ds").head(HORIZON)

    if len(df_train) < ROLLING_WINDOW_HOURS + 500 or len(df_test) < HORIZON // 2:
        lambda_sweep_results[fold_idx] = [float("nan")] * len(LAMBDA_SWEEP)
        continue

    actual_prices = df_test["price"].to_numpy().astype(float)
    if len(actual_prices) < HORIZON:
        lambda_sweep_results[fold_idx] = [float("nan")] * len(LAMBDA_SWEEP)
        continue

    gen_sweep = SpikeScenarioGenerator(
        n_scenarios=N_SCENARIOS,
        persistence_gamma=1.5,
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE_P95,
        random_seed=fold_idx * 100 + 95,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen_sweep.fit(df_train, price_col="price", feature_cols=FEATURE_COLS,
                      residual_col="residual_demand", quarter_col="quarter")
        scenarios = gen_sweep.generate(df_test, feature_cols=FEATURE_COLS,
                                       residual_col="residual_demand", quarter_col="quarter")

    fold_pnl_by_lam = []
    for lam in LAMBDA_SWEEP:
        opt = CVaRBatteryOptimizer(battery_spec=BATTERY, lambda_cvar=lam, alpha=0.9)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = opt.optimize(scenarios)
        fold_pnl = mip_pnl(actual_prices, res.charge, res.discharge)
        fold_pnl_by_lam.append(fold_pnl)
        capture = fold_pnl / PERFECT_PNL * 100.0
        print(f"  Fold {fold_idx+1}, λ={lam}: PnL={fold_pnl:.2f} EUR ({capture:.2f}% capture)")

    lambda_sweep_results[fold_idx] = fold_pnl_by_lam

# ---------------------------------------------------------------------------
# Step 6: 8-fold walk-forward evaluation — 4 variants (p95 threshold)
# ---------------------------------------------------------------------------
print("\n=== Step 6: 8-fold walk-forward evaluation (4 variants, p95 threshold) ===")

fold_results: list[dict] = []

# For spike fold plots
best_spike_fold_data: dict | None = None
best_spike_coverage = -1.0

# Collect p_hat by hour-of-day for spike probability profile plot
all_phat_by_hour: dict[int, list[float]] = {h: [] for h in range(24)}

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

    actual_prices = df_test["price"].to_numpy().astype(float)
    n_hours = len(actual_prices)

    # Compute p95 fold threshold
    theta_train_p95 = SpikePriceClassifier.compute_rolling_threshold(
        df_train["price"],
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE_P95,
        shift_hours=24,
    ).to_numpy()
    valid_theta_p95 = theta_train_p95[np.isfinite(theta_train_p95)]
    fold_threshold_p95 = float(valid_theta_p95[-1]) if len(valid_theta_p95) > 0 else float("nan")

    # Also compute p90 threshold for comparison
    theta_train_p90 = SpikePriceClassifier.compute_rolling_threshold(
        df_train["price"],
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE_P90,
        shift_hours=24,
    ).to_numpy()
    valid_theta_p90 = theta_train_p90[np.isfinite(theta_train_p90)]
    fold_threshold_p90 = float(valid_theta_p90[-1]) if len(valid_theta_p90) > 0 else float("nan")

    # p95 spike labels
    y_test_p95 = (actual_prices > fold_threshold_p95).astype(int) if np.isfinite(fold_threshold_p95) else np.zeros(n_hours, dtype=int)
    n_spikes_p95 = int(y_test_p95.sum())

    print(f"  Train: {len(df_train)} rows")
    print(f"  p90 threshold: {fold_threshold_p90:.2f} EUR/MWh, spikes: {int((actual_prices > fold_threshold_p90).sum())}")
    print(f"  p95 threshold: {fold_threshold_p95:.2f} EUR/MWh, spikes: {n_spikes_p95}")

    perfect_pnl_fold = perfect_pnl_for_window(actual_prices)

    # Fit SpikeScenarioGenerator with p95 threshold
    gen = SpikeScenarioGenerator(
        n_scenarios=N_SCENARIOS,
        persistence_gamma=1.5,
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE_P95,
        random_seed=fold_i * 100 + 95,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen.fit(df_train, price_col="price", feature_cols=FEATURE_COLS,
                residual_col="residual_demand", quarter_col="quarter")
        scenarios = gen.generate(df_test, feature_cols=FEATURE_COLS,
                                 residual_col="residual_demand", quarter_col="quarter")

    # Get calibrated spike probabilities for the test window
    p_hat = gen._predict_calibrated_proba(df_test)

    # Accumulate p_hat by hour-of-day for profile plot
    if "ds" in df_test.columns:
        hours_of_day = df_test["ds"].dt.hour().to_numpy()
        for h_idx, h_of_day in enumerate(hours_of_day):
            if h_idx < len(p_hat) and np.isfinite(p_hat[h_idx]):
                all_phat_by_hour[int(h_of_day)].append(float(p_hat[h_idx]))

    # --- Spike quality metrics (p95) ---
    spike_hours_idx = np.where(y_test_p95 == 1)[0]
    non_spike_hours_idx = np.where(y_test_p95 == 0)[0]

    if len(spike_hours_idx) > 0:
        covered = sum(1 for h in spike_hours_idx if np.any(scenarios[:, h] > fold_threshold_p95))
        spike_coverage_p95 = covered / len(spike_hours_idx)
        mean_p_hat_spike = float(np.mean(p_hat[spike_hours_idx])) if np.isfinite(p_hat[spike_hours_idx]).any() else float("nan")
    else:
        spike_coverage_p95 = float("nan")
        mean_p_hat_spike = float("nan")

    if len(non_spike_hours_idx) > 0:
        total_non_spike_scenario_hours = N_SCENARIOS * len(non_spike_hours_idx)
        false_pos = sum(int(np.sum(scenarios[:, h] > fold_threshold_p95)) for h in non_spike_hours_idx)
        fpr_p95 = false_pos / total_non_spike_scenario_hours
    else:
        fpr_p95 = float("nan")

    print(f"  p95 spike coverage: {spike_coverage_p95}")
    print(f"  p95 FPR: {fpr_p95}")
    if len(spike_hours_idx) > 0:
        print(f"  Covered {covered}/{len(spike_hours_idx)} spike hours")

    # --- Run 4 variants ---
    variant_pnls: dict[str, float] = {}

    # Stoch λ=0
    opt_stoch = NonAnticipatativeStochasticOptimizer(battery_spec=BATTERY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result_stoch = opt_stoch.optimize(scenarios)
    pnl_stoch = mip_pnl(actual_prices, result_stoch.charge, result_stoch.discharge)
    variant_pnls["stoch_lam0"] = pnl_stoch

    # CVaR λ=0.05
    opt_cvar005 = CVaRBatteryOptimizer(battery_spec=BATTERY, lambda_cvar=0.05, alpha=0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result_cvar005 = opt_cvar005.optimize(scenarios)
    pnl_cvar005 = mip_pnl(actual_prices, result_cvar005.charge, result_cvar005.discharge)
    variant_pnls["cvar_005"] = pnl_cvar005

    # CVaR λ=0.1
    opt_cvar01 = CVaRBatteryOptimizer(battery_spec=BATTERY, lambda_cvar=0.1, alpha=0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result_cvar01 = opt_cvar01.optimize(scenarios)
    pnl_cvar01 = mip_pnl(actual_prices, result_cvar01.charge, result_cvar01.discharge)
    variant_pnls["cvar_01"] = pnl_cvar01

    # CVaR λ=0.2
    opt_cvar02 = CVaRBatteryOptimizer(battery_spec=BATTERY, lambda_cvar=0.2, alpha=0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result_cvar02 = opt_cvar02.optimize(scenarios)
    pnl_cvar02 = mip_pnl(actual_prices, result_cvar02.charge, result_cvar02.discharge)
    variant_pnls["cvar_02"] = pnl_cvar02

    def capture(pnl: float) -> float:
        return pnl / PERFECT_PNL * 100.0

    fold_result = {
        "fold": fold_i,
        "test_ts": str(test_ts),
        "n_train": len(df_train),
        "n_test": n_hours,
        "n_spikes_p90": int((actual_prices > fold_threshold_p90).sum()) if np.isfinite(fold_threshold_p90) else 0,
        "n_spikes_p95": n_spikes_p95,
        "fold_threshold_p90": fold_threshold_p90,
        "fold_threshold_p95": fold_threshold_p95,
        "spike_coverage_p95": spike_coverage_p95,
        "fpr_p95": fpr_p95,
        "mean_p_hat_spike": mean_p_hat_spike,
        "perfect_pnl_fold": perfect_pnl_fold,
        "pnl_stoch": pnl_stoch,
        "pnl_cvar005": pnl_cvar005,
        "pnl_cvar01": pnl_cvar01,
        "pnl_cvar02": pnl_cvar02,
        "capture_stoch": capture(pnl_stoch),
        "capture_cvar005": capture(pnl_cvar005),
        "capture_cvar01": capture(pnl_cvar01),
        "capture_cvar02": capture(pnl_cvar02),
    }
    fold_results.append(fold_result)

    # Keep best spike fold for dispatch plot
    sc_val = spike_coverage_p95 if np.isfinite(spike_coverage_p95 if spike_coverage_p95 is not None else float("nan")) else -1.0
    if sc_val > best_spike_coverage and n_spikes_p95 > 0:
        best_spike_coverage = sc_val
        best_spike_fold_data = {
            "fold_i": fold_i,
            "actual_prices": actual_prices,
            "scenarios": scenarios,
            "fold_threshold_p95": fold_threshold_p95,
            "y_test_p95": y_test_p95,
            "result_stoch": result_stoch,
            "result_cvar005": result_cvar005,
            "result_cvar01": result_cvar01,
            "result_cvar02": result_cvar02,
            "spike_coverage_p95": spike_coverage_p95,
            "pnl_stoch": pnl_stoch,
            "pnl_cvar005": pnl_cvar005,
            "pnl_cvar01": pnl_cvar01,
            "pnl_cvar02": pnl_cvar02,
        }

    print(f"  PnL: Stoch={pnl_stoch:.2f}, CVaR0.05={pnl_cvar005:.2f}, "
          f"CVaR0.1={pnl_cvar01:.2f}, CVaR0.2={pnl_cvar02:.2f} EUR")
    print(f"  Capture: Stoch={capture(pnl_stoch):.2f}%, CVaR0.05={capture(pnl_cvar005):.2f}%, "
          f"CVaR0.1={capture(pnl_cvar01):.2f}%, CVaR0.2={capture(pnl_cvar02):.2f}%")

# ---------------------------------------------------------------------------
# Step 7: Aggregate statistics
# ---------------------------------------------------------------------------
print("\n=== Step 7: Aggregate results ===")

valid_folds = [r for r in fold_results if np.isfinite(r["pnl_stoch"])]
n_valid = len(valid_folds)

mean_fpr_p95 = float("nan")
mean_coverage_p95 = float("nan")

if n_valid > 0:
    pnl_keys = ["pnl_stoch", "pnl_cvar005", "pnl_cvar01", "pnl_cvar02"]
    capture_keys = ["capture_stoch", "capture_cvar005", "capture_cvar01", "capture_cvar02"]

    total_pnls = {k: sum(r[k] for r in valid_folds if np.isfinite(r[k])) for k in pnl_keys}
    total_captures = {k: total_pnls[f"pnl_{k.split('_', 1)[1]}"] / PERFECT_PNL * 100.0 for k in capture_keys}
    mean_captures = {k: float(np.nanmean([r[k] for r in valid_folds])) for k in capture_keys}

    # FPR and coverage stats
    fpr_vals = [r["fpr_p95"] for r in valid_folds if np.isfinite(r["fpr_p95"])]
    cov_vals = [r["spike_coverage_p95"] for r in valid_folds if np.isfinite(r["spike_coverage_p95"])]
    mean_fpr_p95 = float(np.mean(fpr_vals)) * 100.0 if fpr_vals else float("nan")
    mean_coverage_p95 = float(np.mean(cov_vals)) * 100.0 if cov_vals else float("nan")

    print(f"\n--- p95 Classifier Metrics ---")
    print(f"  Mean FPR (p95):      {mean_fpr_p95:.2f}%  (p90 baseline: {P90_FPR:.1f}%)")
    print(f"  Mean coverage (p95): {mean_coverage_p95:.2f}%  (p90 baseline: {P90_COVERAGE:.1f}%)")

    print(f"\n--- PnL Summary ---")
    for vname, pk, ck in zip(VARIANT_NAMES, pnl_keys, capture_keys):
        tp = total_pnls[pk]
        tc = total_captures[ck]
        mc = mean_captures[ck]
        delta = tc - LOCKED_BASELINE_PCT
        beats_stoch = tc > P90_STOCH_PCT
        beats_best = tc > CURRENT_BEST_PCT
        print(f"  {vname:20s}: total={tp:.2f} EUR, capture={tc:.2f}%, mean={mc:.2f}%, "
              f"delta_baseline={delta:+.2f}%, beats_p90_stoch={beats_stoch}, beats_90.76={beats_best}")

    # Best CVaR variant
    cvar_captures = {
        "CVaR λ=0.05": total_captures["capture_cvar005"],
        "CVaR λ=0.1": total_captures["capture_cvar01"],
        "CVaR λ=0.2": total_captures["capture_cvar02"],
    }
    best_cvar_name = max(cvar_captures, key=lambda k: cvar_captures[k] if np.isfinite(cvar_captures[k]) else -np.inf)
    best_cvar_pct = cvar_captures[best_cvar_name]
    print(f"\n  Best CVaR (p95): {best_cvar_name} = {best_cvar_pct:.2f}%  (p90 best = {P90_CVAR_BEST_PCT}%)")
    print(f"  p90 Stoch λ=0: {P90_STOCH_PCT}%")

    # Lambda sweep mean
    all_sweep_pnls: dict[float, list[float]] = {lam: [] for lam in LAMBDA_SWEEP}
    for fold_idx, pnls in lambda_sweep_results.items():
        for lam, p in zip(LAMBDA_SWEEP, pnls):
            if np.isfinite(p):
                all_sweep_pnls[lam].append(p)
    mean_sweep_pnl = {lam: np.mean(v) if v else float("nan") for lam, v in all_sweep_pnls.items()}
    best_lambda = max(
        mean_sweep_pnl,
        key=lambda lam: mean_sweep_pnl[lam] if np.isfinite(mean_sweep_pnl[lam]) else -np.inf,
    )
    print(f"\n  Lambda sweep mean PnL: {mean_sweep_pnl}")
    print(f"  Best lambda from p95 sweep: {best_lambda}")

# ---------------------------------------------------------------------------
# Step 8: Save fold_results.csv
# ---------------------------------------------------------------------------
csv_path = OUT_DIR / "fold_results.csv"
if fold_results:
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_results[0].keys()))
        writer.writeheader()
        writer.writerows(fold_results)
    print(f"\nSaved fold results: {csv_path}")

# ---------------------------------------------------------------------------
# Step 9: Plots
# ---------------------------------------------------------------------------
print("\n=== Step 9: Generate plots ===")

variant_colors = ["#2ca02c", "#d62728", "#9467bd", "#8c564b"]

# --- Plot 1: FPR vs Coverage comparison (p90 vs p95) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
fig.suptitle("p95 vs p90 Threshold: FPR and Spike Coverage Comparison", fontsize=13, fontweight="bold")

ax = axes[0]
labels = ["p90 (baseline)", "p95 (this exp)"]
fpr_vals_plot = [P90_FPR, mean_fpr_p95 if np.isfinite(mean_fpr_p95) else 0.0]
bar_colors = ["#ff7f0e", "#1f77b4"]
bars = ax.bar(labels, fpr_vals_plot, color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.8)
ax.axhline(10.0, color="green", linestyle="--", lw=1.5, label="Target FPR = 10%")
for bar, val in zip(bars, fpr_vals_plot):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_ylabel("False Positive Rate (%)")
ax.set_title("FPR: p90 vs p95")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim([0, max(P90_FPR, mean_fpr_p95 if np.isfinite(mean_fpr_p95) else 0) * 1.3 + 5])

ax = axes[1]
cov_vals_plot = [P90_COVERAGE, mean_coverage_p95 if np.isfinite(mean_coverage_p95) else 0.0]
bars = ax.bar(labels, cov_vals_plot, color=bar_colors, alpha=0.85, edgecolor="black", linewidth=0.8)
ax.axhline(60.0, color="green", linestyle="--", lw=1.5, label="Min coverage = 60%")
for bar, val in zip(bars, cov_vals_plot):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_ylabel("Spike Coverage (%)")
ax.set_title("Coverage: p90 vs p95")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim([0, 105])

fig.tight_layout()
save_fig(fig, "fpr_coverage_comparison_p90_vs_p95.png")

# --- Plot 2: PnL capture comparison (grouped bars: 4 variants × 8 folds + mean) ---
if valid_folds:
    fold_nums = [r["fold"] for r in valid_folds]
    capture_data = {
        "Stoch λ=0": [r["capture_stoch"] for r in valid_folds],
        "CVaR λ=0.05": [r["capture_cvar005"] for r in valid_folds],
        "CVaR λ=0.1": [r["capture_cvar01"] for r in valid_folds],
        "CVaR λ=0.2": [r["capture_cvar02"] for r in valid_folds],
    }

    fig, ax = plt.subplots(figsize=(14, 6))
    n_variants = len(capture_data)
    n_folds_plot = len(valid_folds)
    x = np.arange(n_folds_plot + 1)
    width = 0.2
    offsets = np.linspace(-(n_variants - 1) / 2, (n_variants - 1) / 2, n_variants) * width

    for vi, (vname, captures) in enumerate(capture_data.items()):
        bar_x = x[:-1] + offsets[vi]
        ax.bar(bar_x, captures, width, label=vname, color=variant_colors[vi], alpha=0.8)
        mean_cap = float(np.nanmean(captures))
        ax.bar(x[-1] + offsets[vi], mean_cap, width, color=variant_colors[vi], alpha=0.8)

    ax.axhline(CURRENT_BEST_PCT, color="red", linestyle="--", linewidth=2,
               label=f"Current best {CURRENT_BEST_PCT:.2f}% (90.76%)")
    ax.axhline(LOCKED_BASELINE_PCT, color="gray", linestyle="--", linewidth=1.5,
               label=f"Locked baseline {LOCKED_BASELINE_PCT:.2f}%")
    ax.axhline(P90_STOCH_PCT, color="black", linestyle=":", linewidth=1.5,
               label=f"p90 Stoch λ=0 {P90_STOCH_PCT:.2f}%")
    ax.axhline(P90_CVAR_BEST_PCT, color="darkorange", linestyle=":", linewidth=1.5,
               label=f"p90 CVaR best {P90_CVAR_BEST_PCT:.2f}%")

    ax.set_xticks(x)
    fold_labels = [f"Fold {r['fold']}" for r in valid_folds] + ["Mean"]
    ax.set_xticklabels(fold_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("PnL Capture (%)")
    ax.set_title("PnL Capture Comparison — p95 Threshold, 4 Variants × Folds")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "pnl_capture_comparison.png")

# --- Plot 3: Cumulative PnL curves ---
if valid_folds:
    pnl_data = {
        "Stoch λ=0": [r["pnl_stoch"] for r in valid_folds],
        "CVaR λ=0.05": [r["pnl_cvar005"] for r in valid_folds],
        "CVaR λ=0.1": [r["pnl_cvar01"] for r in valid_folds],
        "CVaR λ=0.2": [r["pnl_cvar02"] for r in valid_folds],
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    for vi, (vname, pnls) in enumerate(pnl_data.items()):
        cum_pnl = np.cumsum(pnls)
        ax.plot(range(1, len(cum_pnl) + 1), cum_pnl, marker="o", label=vname,
                color=variant_colors[vi], linewidth=2)

    # Add reference lines from p90 baseline
    ax.set_xlabel("Fold")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.set_title("Cumulative PnL Across Folds — p95 Threshold, All 4 Variants")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "cumulative_pnl_all_variants.png")

# --- Plot 4: Lambda sensitivity on 3 folds (p95) ---
fig, ax = plt.subplots(figsize=(9, 5))
fold_sweep_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
for ci, (fold_idx, pnls) in enumerate(lambda_sweep_results.items()):
    valid = [(lam, p) for lam, p in zip(LAMBDA_SWEEP, pnls) if np.isfinite(p)]
    if valid:
        lams, pnl_vals = zip(*valid)
        capture_vals = [p / PERFECT_PNL * 100 for p in pnl_vals]
        ax.plot(lams, capture_vals, marker="o", color=fold_sweep_colors[ci % len(fold_sweep_colors)],
                label=f"Fold {fold_idx + 1} (p95)", linewidth=2)
ax.axhline(CURRENT_BEST_PCT, color="red", linestyle="--", alpha=0.7,
           label=f"Current best {CURRENT_BEST_PCT:.2f}%")
ax.axhline(LOCKED_BASELINE_PCT, color="gray", linestyle="--", alpha=0.7,
           label=f"Locked baseline {LOCKED_BASELINE_PCT:.2f}%")
ax.axhline(P90_STOCH_PCT, color="black", linestyle=":", alpha=0.6,
           label=f"p90 Stoch λ=0 ref {P90_STOCH_PCT:.2f}%")
ax.set_xlabel("lambda_cvar")
ax.set_ylabel("PnL Capture (%)")
ax.set_title("CVaR Lambda Sensitivity — p95 Threshold (3 Representative Folds)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
fig.tight_layout()
save_fig(fig, "lambda_sensitivity_p95.png")

# --- Plot 5: Dispatch schedule for highest-spike-coverage fold ---
if best_spike_fold_data is not None:
    fd = best_spike_fold_data
    ap = fd["actual_prices"]
    thr = fd["fold_threshold_p95"]
    hours = np.arange(len(ap))
    r_stoch = fd["result_stoch"]
    r_cvar01 = fd["result_cvar01"]

    # Find best CVaR variant for this fold
    pnl_cvar_vals = {
        "CVaR λ=0.05": (fd["pnl_cvar005"], fd["result_cvar005"]),
        "CVaR λ=0.1": (fd["pnl_cvar01"], fd["result_cvar01"]),
        "CVaR λ=0.2": (fd["pnl_cvar02"], fd["result_cvar02"]),
    }
    best_cvar_fold_name = max(pnl_cvar_vals, key=lambda k: pnl_cvar_vals[k][0])
    best_cvar_fold_result = pnl_cvar_vals[best_cvar_fold_name][1]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(
        f"Dispatch Schedule — p95 Threshold, Spike Fold {fd['fold_i']} "
        f"(spike coverage={fd['spike_coverage_p95']:.1%})",
        fontsize=11,
    )

    ax0 = axes[0]
    ax0.plot(hours, ap, "k-", linewidth=1.5, label="Actual price", zorder=5)
    # Fan of scenarios
    for s in range(min(fd["scenarios"].shape[0], 20)):
        ax0.plot(hours, fd["scenarios"][s], "steelblue", alpha=0.1, lw=0.5)
    ax0.plot(hours, fd["scenarios"].mean(axis=0), "steelblue", lw=1.5, alpha=0.7, label="Mean scenario")
    if np.isfinite(thr):
        ax0.axhline(thr, color="orange", linestyle=":", alpha=0.8, label=f"p95 θ={thr:.0f} EUR/MWh")
    spike_idx = np.where(fd["y_test_p95"] == 1)[0]
    if len(spike_idx) > 0:
        ax0.scatter(spike_idx, ap[spike_idx], color="red", s=60, zorder=5, label="Actual spike hours")
    ax0.set_ylabel("Price (EUR/MWh)")
    ax0.legend(fontsize=8)
    ax0.grid(True, alpha=0.3)

    ax1 = axes[1]
    ax1.bar(hours - 0.2, r_stoch.charge, 0.4, color="#2ca02c", alpha=0.7, label="Stoch λ=0: Charge")
    ax1.bar(hours - 0.2, -r_stoch.discharge, 0.4, color="#2ca02c", alpha=0.3)
    ax1.bar(hours + 0.2, best_cvar_fold_result.charge, 0.4, color="#9467bd", alpha=0.7,
            label=f"{best_cvar_fold_name}: Charge")
    ax1.bar(hours + 0.2, -best_cvar_fold_result.discharge, 0.4, color="#9467bd", alpha=0.3)
    ax1.set_ylabel("MW (charge pos, discharge neg)")
    ax1.set_title(f"Charge/Discharge: Stoch λ=0 vs {best_cvar_fold_name}")
    ax1.legend(fontsize=8)
    ax1.axhline(0, color="k", linewidth=0.5)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[2]
    ax2.plot(hours, r_stoch.soc, color="#2ca02c", linewidth=2, label="Stoch λ=0 SOC")
    ax2.plot(hours, r_cvar01.soc, color="#9467bd", linewidth=2, linestyle="--", label="CVaR λ=0.1 SOC")
    ax2.plot(hours, best_cvar_fold_result.soc, color="#8c564b", linewidth=2, linestyle=":",
             label=f"{best_cvar_fold_name} SOC")
    ax2.set_xlabel("Hour in window")
    ax2.set_ylabel("SOC (MWh)")
    ax2.set_title("State of Charge Trajectories")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, "dispatch_schedule_spike_fold.png")

# --- Plot 6: Spike probability profile by hour-of-day (p95) ---
hours_of_day_list = list(range(24))
mean_phat_by_hour = []
for h in hours_of_day_list:
    vals = all_phat_by_hour[h]
    mean_phat_by_hour.append(float(np.mean(vals)) if vals else float("nan"))

# p90 reference: we re-compute on fold 1 training data for visual comparison
# For simplicity, use estimated relative values based on classification boundary
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(hours_of_day_list, mean_phat_by_hour, color="#1f77b4", alpha=0.8, edgecolor="white",
       label="Mean p̂ by hour (p95 threshold)")
ax.set_xlabel("Hour of Day (UTC)")
ax.set_ylabel("Mean calibrated spike probability p̂")
ax.set_title(
    "Spike Probability Profile by Hour-of-Day — p95 Threshold\n"
    "(fewer hours flagged — concentration on true spike hours expected)"
)
ax.set_xticks(hours_of_day_list)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save_fig(fig, "spike_probability_profile_p95.png")

# ---------------------------------------------------------------------------
# Step 10: Summary.md
# ---------------------------------------------------------------------------
print("\n=== Step 10: Write summary.md ===")

summary_path = OUT_DIR / "summary.md"

with open(summary_path, "w") as f:
    f.write("# Spike Follow-up: p95 Threshold Experiment\n\n")
    f.write(f"**Date:** {datetime.now(tz=timezone.utc).isoformat()}\n")
    f.write(f"**Results dir:** {OUT_DIR}\n\n")

    f.write("## Configuration\n")
    f.write(f"- Threshold quantile: p95 (vs p90 baseline)\n")
    f.write(f"- N_SCENARIOS: {N_SCENARIOS}, N_FOLDS: {N_FOLDS}, HORIZON: {HORIZON}\n")
    f.write(f"- Battery: {BATTERY.capacity_mwh} MWh / {BATTERY.max_charge_power_mw} MW, "
            f"eff={BATTERY.eff_charge*BATTERY.eff_discharge:.4f} round-trip\n")
    f.write(f"- Perfect PnL: {PERFECT_PNL} EUR (100% capture)\n")
    f.write(f"- Locked baseline: {LOCKED_BASELINE_PCT}% ({LOCKED_BASELINE_EUR} EUR)\n")
    f.write(f"- Current best: {CURRENT_BEST_PCT}%\n\n")

    f.write("## Key Metrics: p95 vs p90 Comparison\n\n")
    f.write("| Metric | p90 (iter 2/3) | p95 (this exp) | Change |\n")
    f.write("|---|---|---|---|\n")
    fpr_change = (mean_fpr_p95 - P90_FPR) if np.isfinite(mean_fpr_p95) else float("nan")
    cov_change = (mean_coverage_p95 - P90_COVERAGE) if np.isfinite(mean_coverage_p95) else float("nan")
    f.write(f"| Mean FPR | {P90_FPR:.1f}% | {mean_fpr_p95:.1f}% | {fpr_change:+.1f} pp |\n")
    f.write(f"| Mean Spike Coverage | {P90_COVERAGE:.1f}% | {mean_coverage_p95:.1f}% | {cov_change:+.1f} pp |\n")

    if n_valid > 0:
        f.write(f"\n## Lambda Sensitivity Sweep (3 folds, p95)\n")
        f.write("| λ | Mean PnL (EUR) | Mean Capture |\n")
        f.write("|---|---|---|\n")
        for lam in LAMBDA_SWEEP:
            mp = mean_sweep_pnl.get(lam, float("nan"))
            mc = mp / PERFECT_PNL * 100.0 if np.isfinite(mp) else float("nan")
            f.write(f"| {lam} | {mp:.2f} | {mc:.2f}% |\n")
        f.write(f"\n**Best lambda from p95 sweep:** {best_lambda}\n\n")

        f.write("## Per-Variant Results\n")
        f.write("| Variant | Total PnL (EUR) | Total Capture | Mean Capture | vs p90 CVaR best (44.11%) | vs p90 Stoch λ=0 (53.32%) |\n")
        f.write("|---|---|---|---|---|---|\n")

        for vname, pk, ck in zip(VARIANT_NAMES, pnl_keys, capture_keys):
            tp = total_pnls[pk]
            tc = total_captures[ck]
            mc = mean_captures[ck]
            d_cvar = tc - P90_CVAR_BEST_PCT
            d_stoch = tc - P90_STOCH_PCT
            f.write(f"| {vname} | {tp:.2f} | {tc:.2f}% | {mc:.2f}% | {d_cvar:+.2f}% | {d_stoch:+.2f}% |\n")

        f.write(f"\n**Best CVaR variant (p95):** {best_cvar_name} = {best_cvar_pct:.2f}%\n")
        f.write(f"**p90 CVaR best:**             44.11%\n")
        f.write(f"**p90 Stoch λ=0:**             53.32%\n")
        f.write(f"**Locked baseline:**            {LOCKED_BASELINE_PCT}%\n")
        f.write(f"**Current best:**               {CURRENT_BEST_PCT}%\n\n")

        if best_cvar_pct > P90_CVAR_BEST_PCT:
            f.write(f"CVaR p95 **IMPROVES** over p90 CVaR best: {best_cvar_pct:.2f}% vs 44.11% (+{best_cvar_pct - P90_CVAR_BEST_PCT:.2f} pp).\n")
        else:
            f.write(f"CVaR p95 does NOT improve over p90 CVaR best: {best_cvar_pct:.2f}% vs 44.11%.\n")

        if best_cvar_pct > P90_STOCH_PCT:
            f.write(f"CVaR p95 **BEATS** p90 Stoch λ=0: {best_cvar_pct:.2f}% vs 53.32% (+{best_cvar_pct - P90_STOCH_PCT:.2f} pp).\n")
        else:
            f.write(f"CVaR p95 does NOT beat p90 Stoch λ=0: {best_cvar_pct:.2f}% vs 53.32%.\n")

        if best_cvar_pct > CURRENT_BEST_PCT:
            f.write(f"**NEW BEST: {best_cvar_name} {best_cvar_pct:.2f}% > {CURRENT_BEST_PCT}% current best.**\n\n")
        else:
            f.write(f"Does NOT beat current best ({CURRENT_BEST_PCT}%).\n\n")

        f.write("## Fold-Level Results\n")
        f.write("| Fold | θ_p95 | n_spikes_p95 | FPR | Coverage | Stoch | CVaR0.05 | CVaR0.1 | CVaR0.2 | Perfect |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in valid_folds:
            cov_str = f"{r['spike_coverage_p95']:.3f}" if np.isfinite(r["spike_coverage_p95"]) else "N/A"
            fpr_str = f"{r['fpr_p95']:.3f}" if np.isfinite(r["fpr_p95"]) else "N/A"
            f.write(
                f"| {r['fold']} | {r['fold_threshold_p95']:.1f} | {r['n_spikes_p95']} | "
                f"{fpr_str} | {cov_str} | "
                f"{r['pnl_stoch']:.2f} | {r['pnl_cvar005']:.2f} | {r['pnl_cvar01']:.2f} | "
                f"{r['pnl_cvar02']:.2f} | {r['perfect_pnl_fold']:.2f} |\n"
            )

    f.write("\n## Plots Saved\n")
    for p in SAVED_PLOTS:
        f.write(f"  - {p}\n")

print(f"Saved summary: {summary_path}")

# ---------------------------------------------------------------------------
# Final console summary
# ---------------------------------------------------------------------------
print("\n=== FINAL SUMMARY ===")
print(f"\n  p95 FPR:       {mean_fpr_p95:.2f}%  (p90 baseline: {P90_FPR:.1f}%)")
print(f"  p95 Coverage:  {mean_coverage_p95:.2f}%  (p90 baseline: {P90_COVERAGE:.1f}%)")
if n_valid > 0:
    for vname, pk, ck in zip(VARIANT_NAMES, pnl_keys, capture_keys):
        tc = total_captures[ck]
        delta = tc - LOCKED_BASELINE_PCT
        print(f"  {vname:20s}: capture={tc:.2f}%, delta_baseline={delta:+.2f}%")

    print(f"\n  Best CVaR (p95): {best_cvar_name} = {best_cvar_pct:.2f}%")
    print(f"  p90 CVaR best:   44.11%")
    print(f"  p90 Stoch λ=0:   53.32%")
    if best_cvar_pct > P90_CVAR_BEST_PCT:
        print(f"  *** p95 CVaR IMPROVES over p90 CVaR best ***")
    if best_cvar_pct > P90_STOCH_PCT:
        print(f"  *** p95 CVaR BEATS p90 Stoch λ=0 ***")
    if best_cvar_pct > CURRENT_BEST_PCT:
        print(f"  *** NEW BEST: {best_cvar_name} {best_cvar_pct:.2f}% > {CURRENT_BEST_PCT}% ***")

print(f"\nResults dir: {OUT_DIR}")
print("Done.")
