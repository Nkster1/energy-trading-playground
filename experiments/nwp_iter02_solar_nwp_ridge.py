"""
NWP Pipeline Iter 02: Solar forecast with NWP cloud cover + radiation.

Compares three models on gen_solar (absolute MW):
  1. ridge_base: RidgeForecaster with base features (sin/cos, lags, rolling mean)
  2. ridge_nwp:  RidgeForecaster with NWP-augmented features (cloudcover_da, radiation_da + interactions)
  3. rf_nwp:     RandomForestForecaster(n=100) with NWP-augmented features

All NWP features use 24h shift (_da suffix) to prevent look-ahead leakage.
Stop condition: if Ridge+NWP improvement < 5 pp WAPE vs baseline, try 12h shift.

Outputs (experiments/results/nwp_iter02_solar_nwp_ridge/{timestamp}/):
  solar_wape_comparison.csv
  plot_forecast_diagnostics.png
  forecast_vs_actual_best_median_worst_fold.png
  wape_by_fold.png
  residual_by_hour_and_month.png
  scatter_forecast_vs_actual.png
  feature_importance_ridge_coefficients.png
  wape_improvement_by_fold.png
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from energy_trading.evaluation.forecast_validator import ForecastValidator
from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster
from energy_trading.forecast.models.linear.random_forest_forecaster import RandomForestForecaster
from energy_trading.merit_order.nwp_feature_builders import (
    base_solar_feature_builder,
    solar_nwp_feature_builder,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
MARKET_DATA = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DE_LU = REPO_ROOT / "data" / "nwp" / "open_meteo_DE_LU_2019_2025.parquet"

QUANTITY_NAME = "gen_solar"
HORIZON = 38
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 19

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "nwp_iter02_solar_nwp_ridge" / TIMESTAMP
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Results dir: {OUT_DIR}")

# ---------------------------------------------------------------------------
# Step 1: Load market data, filter post-2019
# ---------------------------------------------------------------------------
print("\n=== Step 1: Load market data (post-2019) ===")
df_market = pl.read_parquet(MARKET_DATA)
cutoff = pl.lit("2019-01-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
df_market = df_market.filter(pl.col("timestamp") >= cutoff)
# Cast to microseconds UTC for join compatibility
df_market = df_market.with_columns(
    pl.col("timestamp").dt.cast_time_unit("us").alias("ds")
)
df_market = df_market.sort("ds")
print(f"Market data: {df_market.shape[0]:,} rows, {df_market['ds'].min()} to {df_market['ds'].max()}")
print(f"gen_solar: min={df_market['gen_solar'].min():.1f}  max={df_market['gen_solar'].max():.1f}  mean={df_market['gen_solar'].mean():.1f} MW")

# ---------------------------------------------------------------------------
# Step 2: Load NWP parquet
# ---------------------------------------------------------------------------
print("\n=== Step 2: Load NWP data ===")
df_nwp = pl.read_parquet(NWP_DE_LU)
print(f"NWP data: {df_nwp.shape[0]:,} rows, columns: {df_nwp.columns}")

# ---------------------------------------------------------------------------
# Step 3: Join on UTC hour
# ---------------------------------------------------------------------------
print("\n=== Step 3: Join market data with NWP ===")
df_joined = df_market.join(
    df_nwp.rename({"time": "ds"}),
    on="ds",
    how="left",
)
print(f"Joined: {df_joined.shape[0]:,} rows")

# Check NaN fraction for NWP columns after join
for col in ["cloudcover", "direct_radiation", "diffuse_radiation"]:
    nan_frac = df_joined[col].is_null().mean()
    print(f"  {col} NaN fraction: {nan_frac:.3%}")

# Select only needed columns for validation (ds + target + NWP source columns)
df_base = df_joined.select(["ds", QUANTITY_NAME])
df_nwp_joined = df_joined.select(["ds", QUANTITY_NAME, "cloudcover", "direct_radiation", "diffuse_radiation"])

# ---------------------------------------------------------------------------
# Step 4: Apply 24h shift and assert correctness
# ---------------------------------------------------------------------------
print("\n=== Step 4: Verify 24h shift correctness (deferred to feature builder) ===")
# The shift is applied inside solar_nwp_feature_builder.
# We verify here that if we apply it manually on the full data, first 24 rows have NaN.
_verify = df_nwp_joined.with_columns(pl.col("cloudcover").shift(24).alias("cloudcover_da"))
_first24_nan = _verify.head(24)["cloudcover_da"].is_null().all()
_row25_not_nan = not _verify.row(24, named=True)["cloudcover_da"] is None
assert _first24_nan, "ASSERTION FAILED: first 24 rows of cloudcover_da should be NaN after shift(24)"
print(f"  Assert OK: first 24 cloudcover_da rows are NaN = {_first24_nan}")
print(f"  Row 25 cloudcover_da value: {_verify.row(24, named=True)['cloudcover_da']:.2f}")

# ---------------------------------------------------------------------------
# Step 5: Initialise models and ForecastValidator
# ---------------------------------------------------------------------------
print("\n=== Step 5: Initialise models ===")

validator = ForecastValidator(
    forecast_hour=10,
    forecast_horizon=HORIZON,
    n_test_periods=N_FOLDS,
    test_frequency_days=TEST_FREQUENCY_DAYS,
)

models = {
    "ridge_base": RidgeForecaster(
        quantity_name=QUANTITY_NAME,
        max_horizon=HORIZON,
        feature_builder=base_solar_feature_builder,
        model_name_override="Ridge (base)",
    ),
    "ridge_nwp": RidgeForecaster(
        quantity_name=QUANTITY_NAME,
        max_horizon=HORIZON,
        feature_builder=solar_nwp_feature_builder,
        model_name_override="Ridge (NWP)",
    ),
    "rf_nwp": RandomForestForecaster(
        quantity_name=QUANTITY_NAME,
        max_horizon=HORIZON,
        n_estimators=100,
        feature_builder=solar_nwp_feature_builder,
        model_name_override="RF (NWP)",
    ),
}

# Data to use per model: base models use df_base, NWP models use df_nwp_joined
data_for_model = {
    "ridge_base": df_base,
    "ridge_nwp": df_nwp_joined,
    "rf_nwp": df_nwp_joined,
}

# ---------------------------------------------------------------------------
# Step 6: Run ForecastValidator for each model
# ---------------------------------------------------------------------------
print("\n=== Step 6: Walk-forward validation ===")
validation_results: dict[str, object] = {}

for model_key, model in models.items():
    print(f"\n--- Model: {model_key} ---")
    data_df = data_for_model[model_key]
    results = validator.validate(model, data_df, quantity_name=QUANTITY_NAME)
    validator.print_summary(results)
    validation_results[model_key] = results

# ---------------------------------------------------------------------------
# Step 7: Collect WAPE per fold and mean ± std
# ---------------------------------------------------------------------------
print("\n=== Step 7: Results summary ===")

wape_table: dict[str, list[float]] = {}
for model_key, results in validation_results.items():
    wapes = [m.wape for m in results.metrics]
    wape_table[model_key] = wapes
    print(f"  {model_key}: WAPE = {np.mean(wapes):.2f}% ± {np.std(wapes):.2f}%  (folds: {wapes})")

# Stop condition check
ridge_base_wape = np.mean(wape_table["ridge_base"])
ridge_nwp_wape = np.mean(wape_table["ridge_nwp"])
improvement = ridge_base_wape - ridge_nwp_wape
print(f"\n  Ridge NWP improvement vs Ridge base: {improvement:+.2f} pp")
if improvement < 5.0:
    print("  WARNING: NWP improvement < 5 pp — stop condition triggered (see direction file)")

# ---------------------------------------------------------------------------
# Step 8: Save results CSV
# ---------------------------------------------------------------------------
print("\n=== Step 8: Save results CSV ===")

fold_indices = list(range(1, N_FOLDS + 1))
rows = []
for fold_i in range(len(fold_indices)):
    row = {"fold": fold_indices[fold_i]}
    for model_key in models:
        wapes = wape_table[model_key]
        if fold_i < len(wapes):
            row[f"wape_{model_key}"] = wapes[fold_i]
        else:
            row[f"wape_{model_key}"] = None
    rows.append(row)

# Add summary row
summary_row = {"fold": "mean"}
for model_key in models:
    wapes = wape_table[model_key]
    summary_row[f"wape_{model_key}"] = np.mean(wapes)
rows.append(summary_row)

std_row = {"fold": "std"}
for model_key in models:
    wapes = wape_table[model_key]
    std_row[f"wape_{model_key}"] = np.std(wapes)
rows.append(std_row)

import csv  # noqa: E402
csv_path = OUT_DIR / "solar_wape_comparison.csv"
with open(csv_path, "w", newline="") as f:
    fieldnames = ["fold"] + [f"wape_{k}" for k in models]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f"  Saved: {csv_path}")

# ---------------------------------------------------------------------------
# Step 9: Plots
# ---------------------------------------------------------------------------
print("\n=== Step 9: Generating plots ===")

ridge_nwp_results = validation_results["ridge_nwp"]
ridge_base_results = validation_results["ridge_base"]
rf_nwp_results = validation_results["rf_nwp"]

# --- Plot 1: plot_forecast_diagnostics.png (ForecastValidator.plot_diagnostics for ridge_nwp) ---
fig = validator.plot_diagnostics(ridge_nwp_results, quantity_name=QUANTITY_NAME)
fig.suptitle("Forecast Diagnostics — Ridge (NWP), gen_solar absolute MW", fontsize=14)
p = OUT_DIR / "plot_forecast_diagnostics.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# --- Plot 2: forecast_vs_actual_best_median_worst_fold.png ---
wapes_ridge_nwp = wape_table["ridge_nwp"]
sorted_folds = sorted(range(len(wapes_ridge_nwp)), key=lambda i: wapes_ridge_nwp[i])
best_fold_idx = sorted_folds[0]
median_fold_idx = sorted_folds[len(sorted_folds) // 2]
worst_fold_idx = sorted_folds[-1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Forecast vs Actual — Ridge(NWP) — Best / Median / Worst WAPE Fold", fontsize=13)

for ax, fold_idx, label in [
    (axes[0], best_fold_idx, f"Best (fold {fold_idx+1}, WAPE={wapes_ridge_nwp[fold_idx]:.1f}%)"),
    (axes[1], median_fold_idx, f"Median (fold {median_fold_idx+1}, WAPE={wapes_ridge_nwp[median_fold_idx]:.1f}%)"),
    (axes[2], worst_fold_idx, f"Worst (fold {worst_fold_idx+1}, WAPE={wapes_ridge_nwp[worst_fold_idx]:.1f}%)"),
]:
    fold_num = fold_idx + 1
    fc = ridge_nwp_results.forecasts.filter(pl.col("fold") == fold_num)
    ac = ridge_nwp_results.actuals.filter(pl.col("fold") == fold_num)
    ax.plot(range(len(ac)), ac[QUANTITY_NAME].to_numpy(), label="Actual", color="black", linewidth=1.2)
    ax.plot(range(len(fc)), fc[QUANTITY_NAME].to_numpy(), label="Forecast", color="steelblue", linewidth=1.2, linestyle="--")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Horizon (h)")
    ax.set_ylabel("gen_solar (MW)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
p = OUT_DIR / "forecast_vs_actual_best_median_worst_fold.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# --- Plot 3: wape_by_fold.png (grouped bars) ---
model_labels = list(models.keys())
model_display = {"ridge_base": "Ridge (base)", "ridge_nwp": "Ridge (NWP)", "rf_nwp": "RF (NWP)"}
colors = ["#4878d0", "#ee854a", "#6acc65"]

n_folds_actual = len(wape_table["ridge_base"])
x = np.arange(n_folds_actual)
width = 0.25

fig, ax = plt.subplots(figsize=(14, 5))
for i, mkey in enumerate(model_labels):
    wapes = wape_table[mkey]
    ax.bar(x + i * width, wapes, width, label=model_display[mkey], color=colors[i], alpha=0.85)

ax.axhline(np.mean(wape_table["ridge_base"]), color=colors[0], linestyle="--", alpha=0.6, linewidth=1)
ax.axhline(np.mean(wape_table["ridge_nwp"]), color=colors[1], linestyle="--", alpha=0.6, linewidth=1)
ax.axhline(np.mean(wape_table["rf_nwp"]), color=colors[2], linestyle="--", alpha=0.6, linewidth=1)
ax.set_xlabel("Fold")
ax.set_ylabel("WAPE (%)")
ax.set_title("WAPE by Fold — Solar gen_solar (absolute MW)")
ax.set_xticks(x + width)
ax.set_xticklabels([f"Fold {i+1}" for i in range(n_folds_actual)])
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p = OUT_DIR / "wape_by_fold.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# --- Plot 4: residual_by_hour_and_month.png ---
fc_all = ridge_nwp_results.forecasts
ac_all = ridge_nwp_results.actuals

residuals_series = fc_all[QUANTITY_NAME] - ac_all[QUANTITY_NAME]
hours_series = ac_all["ds"].dt.hour()
months_series = ac_all["ds"].dt.month()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Residual Analysis — Ridge(NWP) gen_solar", fontsize=13)

# By hour-of-day
ax = axes[0]
hour_residuals = {}
for h in range(24):
    mask = hours_series == h
    hr = residuals_series.filter(mask).to_numpy()
    hour_residuals[h] = hr
hours = sorted(hour_residuals.keys())
means = [np.mean(hour_residuals[h]) if len(hour_residuals[h]) > 0 else 0 for h in hours]
stds = [np.std(hour_residuals[h]) if len(hour_residuals[h]) > 0 else 0 for h in hours]
ax.bar(hours, means, color="steelblue", alpha=0.7, label="Mean residual")
ax.fill_between(hours, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], alpha=0.3, color="steelblue")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Hour of day (UTC)")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by hour-of-day")
ax.legend()
ax.grid(alpha=0.3)

# By month
ax = axes[1]
month_residuals = {}
for m in range(1, 13):
    mask = months_series == m
    mr = residuals_series.filter(mask).to_numpy()
    month_residuals[m] = mr
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
months = sorted(month_residuals.keys())
means_m = [np.mean(month_residuals[m]) if len(month_residuals[m]) > 0 else 0 for m in months]
stds_m = [np.std(month_residuals[m]) if len(month_residuals[m]) > 0 else 0 for m in months]
ax.bar(range(1, 13), means_m, color="coral", alpha=0.7, label="Mean residual")
ax.fill_between(range(1, 13), [m - s for m, s in zip(means_m, stds_m)], [m + s for m, s in zip(means_m, stds_m)], alpha=0.3, color="coral")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Month")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by month")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names, rotation=45)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
p = OUT_DIR / "residual_by_hour_and_month.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# --- Plot 5: scatter_forecast_vs_actual.png (hexbin) ---
fig, ax = plt.subplots(figsize=(7, 6))
actual_arr = ac_all[QUANTITY_NAME].to_numpy()
forecast_arr = fc_all[QUANTITY_NAME].to_numpy()
hb = ax.hexbin(actual_arr, forecast_arr, gridsize=50, cmap="Blues", mincnt=1)
plt.colorbar(hb, ax=ax, label="Count")
lim_max = max(actual_arr.max(), forecast_arr.max()) * 1.05
ax.plot([0, lim_max], [0, lim_max], "r--", alpha=0.8, label="Perfect forecast")
ax.set_xlabel("Actual gen_solar (MW)")
ax.set_ylabel("Forecast gen_solar (MW)")
ax.set_title(f"Forecast vs Actual — Ridge(NWP)  WAPE={np.mean(wapes_ridge_nwp):.2f}%")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
p = OUT_DIR / "scatter_forecast_vs_actual.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# --- Plot 6: feature_importance_ridge_coefficients.png ---
# Get ridge_nwp model, train on full data to get coefficients.
# Use fold 0 (first test fold) model, which is still fitted.
# The forecaster retrains each fold; we get the mean coefficient magnitudes
# from the last fitted model (fold 0 in the sorted walk-forward list = last period trained).
# We use horizon h=12 (midday-ish solar peak) for illustrative coefficient plot.
ridge_nwp_model = models["ridge_nwp"]
H_ILLUSTRATIVE = 12  # horizon step for coefficient plot
if ridge_nwp_model._is_fitted and len(ridge_nwp_model._models) >= H_ILLUSTRATIVE:
    model_h = ridge_nwp_model._models[H_ILLUSTRATIVE - 1]
    scaler_h = ridge_nwp_model._scalers[H_ILLUSTRATIVE - 1]
    feature_names = ridge_nwp_model._feature_names
    coefs = model_h.coef_
    # Unscale to original units: coef_unscaled[i] = coef[i] / std[i]
    coef_magnitudes = np.abs(coefs / scaler_h.scale_)
    sorted_idx = np.argsort(coef_magnitudes)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in sorted_idx],
        coef_magnitudes[sorted_idx],
        color="steelblue",
        alpha=0.8,
    )
    ax.set_xlabel("|Coefficient| / std (unscaled importance)")
    ax.set_title(f"Ridge(NWP) Coefficient Magnitudes — Horizon h={H_ILLUSTRATIVE} (last trained fold)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    p = OUT_DIR / "feature_importance_ridge_coefficients.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {p}")
else:
    print("  Skipped feature importance: model not fitted")

# --- Plot 7: wape_improvement_by_fold.png ---
n_f = min(len(wape_table["ridge_base"]), len(wape_table["ridge_nwp"]))
wape_delta_nwp = [wape_table["ridge_base"][i] - wape_table["ridge_nwp"][i] for i in range(n_f)]
wape_delta_rf = [wape_table["ridge_base"][i] - wape_table["rf_nwp"][i] for i in range(n_f)]

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(n_f)
width = 0.35
ax.bar(x - width / 2, wape_delta_nwp, width, label="Ridge(NWP) vs Ridge(base)", color="#ee854a", alpha=0.85)
ax.bar(x + width / 2, wape_delta_rf, width, label="RF(NWP) vs Ridge(base)", color="#6acc65", alpha=0.85)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(np.mean(wape_delta_nwp), color="#ee854a", linestyle="--", alpha=0.6,
           label=f"Ridge NWP mean delta: {np.mean(wape_delta_nwp):+.1f} pp")
ax.axhline(np.mean(wape_delta_rf), color="#6acc65", linestyle="--", alpha=0.6,
           label=f"RF NWP mean delta: {np.mean(wape_delta_rf):+.1f} pp")
ax.set_xlabel("Fold")
ax.set_ylabel("WAPE improvement (pp, positive = better)")
ax.set_title("WAPE Improvement vs Ridge(base) by Fold")
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {i+1}" for i in range(n_f)])
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
p = OUT_DIR / "wape_improvement_by_fold.png"
fig.savefig(p, dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {p}")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
for model_key in models:
    wapes = wape_table[model_key]
    print(f"  {model_display.get(model_key, model_key):20s}: WAPE = {np.mean(wapes):.2f}% ± {np.std(wapes):.2f}%")

print(f"\n  Ridge NWP improvement vs Ridge base: {improvement:+.2f} pp")
rf_improvement = ridge_base_wape - np.mean(wape_table["rf_nwp"])
print(f"  RF NWP improvement vs Ridge base:    {rf_improvement:+.2f} pp")

best_model = min(wape_table, key=lambda k: np.mean(wape_table[k]))
print(f"\n  Best model: {best_model} (WAPE = {np.mean(wape_table[best_model]):.2f}%)")
print(f"\nResults saved to: {OUT_DIR}")
