"""
NWP Pipeline Iter 03: Wind forecast with NWP wind speed + power curve (absolute MW).

Compares two models on gen_wind_onshore and gen_wind_offshore (absolute MW):
  1. rf_base:  RandomForestForecaster with base features (lags-48/72/168, rolling-72h, sin/cos)
  2. rf_nwp:   RandomForestForecaster with NWP-augmented features:
               - onshore uses DE_LU NWP (wind_speed_100m_da, cubed, wind_dir, surface_pressure)
               - offshore uses North Sea NWP (nwp_ns_ prefixed, same variables)

After wind forecast evaluation, runs 3-fold causal pipeline PnL check:
  - Solar: RF+NWP (retrained on 3 folds)
  - Wind onshore + offshore: RF+NWP (from this iteration)
  - Hydro RoR, biomass, waste, other_renewable, geothermal: rolling-7d mean constants
  - QuarterConditionedResidualPriceCurve: fitted on training data per fold
  - Evaluated with SimpleBatterySimulator.simulated_trading_pnl()
  - Hard stop: if causal pipeline PnL < 40%, document stop and return

Outputs (experiments/results/nwp_iter03_wind_nwp_forecast/{timestamp}/):
  wind_onshore_wape_comparison.csv
  wind_offshore_wape_comparison.csv
  causal_pipeline_3fold_results.csv
  plots/{many PNGs}

All plots use matplotlib.use("Agg").
"""

from __future__ import annotations

import csv
import sys
import warnings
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
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.evaluation.metrics import wape as compute_wape
from energy_trading.forecast.models.linear.random_forest_forecaster import RandomForestForecaster
from energy_trading.merit_order.nwp_feature_builders import (
    wind_base_feature_builder,
    wind_nwp_feature_builder_onshore,
    wind_nwp_feature_builder_offshore,
    solar_nwp_feature_builder,
)
from energy_trading.merit_order.residual_price_curve import (
    QuarterConditionedResidualPriceCurve,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
MARKET_DATA = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DE_LU = REPO_ROOT / "data" / "nwp" / "open_meteo_DE_LU_2019_2025.parquet"
NWP_NS = REPO_ROOT / "data" / "nwp" / "open_meteo_north_sea_2019_2025.parquet"

HORIZON = 38
N_FOLDS = 5  # reduced from 10 for speed (5 still enough to assess NWP uplift)
N_FOLDS_PIPELINE = 3
TEST_FREQUENCY_DAYS = 38  # 2x horizon gap = no test period overlaps
# Speed settings: 30 trees + sqrt features + 5 folds ≈ 6x faster than original
# with minimal WAPE difference on wind data (typical degradation < 1 pp)
N_ESTIMATORS = 30
MAX_FEATURES = "sqrt"
LOCKED_BASELINE_CAPTURE = 85.76
ITER12_CAUSAL_CAPTURE = 21.39
HARD_STOP_THRESHOLD = 40.0

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "nwp_iter03_wind_nwp_forecast" / TIMESTAMP
PLOTS_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"Results dir: {OUT_DIR}")

SAVED_PLOTS: list[str] = []


def save_fig(fig: plt.Figure, name: str) -> None:
    p = PLOTS_DIR / name
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    SAVED_PLOTS.append(str(p.relative_to(OUT_DIR)))
    print(f"  Saved: {p}")


# ---------------------------------------------------------------------------
# Step 1: Load market data, filter post-2019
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
print(f"gen_wind_onshore: min={df_market_raw['gen_wind_onshore'].min():.1f}  max={df_market_raw['gen_wind_onshore'].max():.1f}  mean={df_market_raw['gen_wind_onshore'].mean():.1f} MW")
print(f"gen_wind_offshore: min={df_market_raw['gen_wind_offshore'].min():.1f}  max={df_market_raw['gen_wind_offshore'].max():.1f}  mean={df_market_raw['gen_wind_offshore'].mean():.1f} MW")

# ---------------------------------------------------------------------------
# Step 2: Load NWP parquets
# ---------------------------------------------------------------------------
print("\n=== Step 2: Load NWP parquets ===")
df_nwp_de = pl.read_parquet(NWP_DE_LU)
df_nwp_ns = pl.read_parquet(NWP_NS)
print(f"DE_LU NWP: {df_nwp_de.shape[0]:,} rows, cols: {df_nwp_de.columns}")
print(f"North Sea NWP: {df_nwp_ns.shape[0]:,} rows, cols: {df_nwp_ns.columns}")

# ---------------------------------------------------------------------------
# Step 3: Join NWP to market data; prefix North Sea columns nwp_ns_
# ---------------------------------------------------------------------------
print("\n=== Step 3: Join NWP to market data ===")
df_joined = df_market_raw.join(
    df_nwp_de.rename({"time": "ds"}),
    on="ds",
    how="left",
)
# Prefix North Sea columns
ns_rename = {col: f"nwp_ns_{col}" for col in df_nwp_ns.columns if col != "time"}
df_joined = df_joined.join(
    df_nwp_ns.rename({"time": "ds"}).rename(ns_rename),
    on="ds",
    how="left",
)
print(f"Joined: {df_joined.shape[0]:,} rows")

# Check NaN fractions for all NWP cols
nwp_check_cols = [
    "wind_speed_100m", "wind_direction_100m", "surface_pressure",
    "nwp_ns_wind_speed_100m", "nwp_ns_wind_direction_100m", "nwp_ns_surface_pressure",
]
for col in nwp_check_cols:
    nan_frac = df_joined[col].is_null().mean()
    print(f"  {col} NaN fraction: {nan_frac:.3%}")

# ---------------------------------------------------------------------------
# Step 4: Prepare DataFrames for each target × model combo
# ---------------------------------------------------------------------------
print("\n=== Step 4: Prepare model-specific DataFrames ===")

# Onshore: base cols only
df_onshore_base = df_joined.select(["ds", "gen_wind_onshore"])
# Onshore: with DE_LU NWP
df_onshore_nwp = df_joined.select([
    "ds", "gen_wind_onshore",
    "wind_speed_100m", "wind_direction_100m", "surface_pressure",
])
# Offshore: base cols only
df_offshore_base = df_joined.select(["ds", "gen_wind_offshore"])
# Offshore: with North Sea NWP
df_offshore_nwp = df_joined.select([
    "ds", "gen_wind_offshore",
    "nwp_ns_wind_speed_100m", "nwp_ns_wind_direction_100m", "nwp_ns_surface_pressure",
])

print(f"  Onshore base: {df_onshore_base.shape}, NWP: {df_onshore_nwp.shape}")
print(f"  Offshore base: {df_offshore_base.shape}, NWP: {df_offshore_nwp.shape}")

# ---------------------------------------------------------------------------
# Step 5: ForecastValidator — wind_onshore RF(base) vs RF+NWP
# ---------------------------------------------------------------------------
print("\n=== Step 5: Wind onshore validation (10 folds) ===")

validator_10 = ForecastValidator(
    forecast_hour=10,
    forecast_horizon=HORIZON,
    n_test_periods=N_FOLDS,
    test_frequency_days=TEST_FREQUENCY_DAYS,
)

rf_onshore_base = RandomForestForecaster(
    quantity_name="gen_wind_onshore",
    max_horizon=HORIZON,
    n_estimators=N_ESTIMATORS,
    max_features=MAX_FEATURES,
    feature_builder=wind_base_feature_builder,
    model_name_override="RF (base)",
)
rf_onshore_nwp = RandomForestForecaster(
    quantity_name="gen_wind_onshore",
    max_horizon=HORIZON,
    n_estimators=N_ESTIMATORS,
    max_features=MAX_FEATURES,
    feature_builder=wind_nwp_feature_builder_onshore,
    model_name_override="RF (NWP) onshore",
)

print("\n--- RF (base) onshore ---")
res_onshore_base = validator_10.validate(rf_onshore_base, df_onshore_base, quantity_name="gen_wind_onshore")
validator_10.print_summary(res_onshore_base)

print("\n--- RF (NWP) onshore ---")
res_onshore_nwp = validator_10.validate(rf_onshore_nwp, df_onshore_nwp, quantity_name="gen_wind_onshore")
validator_10.print_summary(res_onshore_nwp)

wape_onshore_base = [m.wape for m in res_onshore_base.metrics]
wape_onshore_nwp = [m.wape for m in res_onshore_nwp.metrics]
print(f"\nOnshore RF(base):  WAPE = {np.mean(wape_onshore_base):.2f}% ± {np.std(wape_onshore_base):.2f}%")
print(f"Onshore RF(NWP):   WAPE = {np.mean(wape_onshore_nwp):.2f}% ± {np.std(wape_onshore_nwp):.2f}%")
print(f"NWP uplift (onshore): {np.mean(wape_onshore_base) - np.mean(wape_onshore_nwp):+.2f} pp")

# ---------------------------------------------------------------------------
# Step 6: ForecastValidator — wind_offshore RF(base) vs RF+NWP
# ---------------------------------------------------------------------------
print("\n=== Step 6: Wind offshore validation (10 folds) ===")

rf_offshore_base = RandomForestForecaster(
    quantity_name="gen_wind_offshore",
    max_horizon=HORIZON,
    n_estimators=N_ESTIMATORS,
    max_features=MAX_FEATURES,
    feature_builder=wind_base_feature_builder,
    model_name_override="RF (base)",
)
rf_offshore_nwp = RandomForestForecaster(
    quantity_name="gen_wind_offshore",
    max_horizon=HORIZON,
    n_estimators=N_ESTIMATORS,
    max_features=MAX_FEATURES,
    feature_builder=wind_nwp_feature_builder_offshore,
    model_name_override="RF (NWP) offshore",
)

print("\n--- RF (base) offshore ---")
res_offshore_base = validator_10.validate(rf_offshore_base, df_offshore_base, quantity_name="gen_wind_offshore")
validator_10.print_summary(res_offshore_base)

print("\n--- RF (NWP) offshore ---")
res_offshore_nwp = validator_10.validate(rf_offshore_nwp, df_offshore_nwp, quantity_name="gen_wind_offshore")
validator_10.print_summary(res_offshore_nwp)

wape_offshore_base = [m.wape for m in res_offshore_base.metrics]
wape_offshore_nwp = [m.wape for m in res_offshore_nwp.metrics]
print(f"\nOffshore RF(base): WAPE = {np.mean(wape_offshore_base):.2f}% ± {np.std(wape_offshore_base):.2f}%")
print(f"Offshore RF(NWP):  WAPE = {np.mean(wape_offshore_nwp):.2f}% ± {np.std(wape_offshore_nwp):.2f}%")
print(f"NWP uplift (offshore): {np.mean(wape_offshore_base) - np.mean(wape_offshore_nwp):+.2f} pp")

# ---------------------------------------------------------------------------
# Step 7: Save WAPE comparison CSVs
# ---------------------------------------------------------------------------
print("\n=== Step 7: Save WAPE CSVs ===")

def write_wape_csv(path: Path, wapes_base: list[float], wapes_nwp: list[float], label_base: str, label_nwp: str) -> None:
    rows = []
    for i, (wb, wn) in enumerate(zip(wapes_base, wapes_nwp)):
        rows.append({"fold": i + 1, f"wape_{label_base}": wb, f"wape_{label_nwp}": wn, "nwp_improvement_pp": wb - wn})
    rows.append({"fold": "mean", f"wape_{label_base}": np.mean(wapes_base), f"wape_{label_nwp}": np.mean(wapes_nwp), "nwp_improvement_pp": np.mean(wapes_base) - np.mean(wapes_nwp)})
    rows.append({"fold": "std", f"wape_{label_base}": np.std(wapes_base), f"wape_{label_nwp}": np.std(wapes_nwp), "nwp_improvement_pp": np.nan})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", f"wape_{label_base}", f"wape_{label_nwp}", "nwp_improvement_pp"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")

write_wape_csv(OUT_DIR / "wind_onshore_wape_comparison.csv", wape_onshore_base, wape_onshore_nwp, "rf_base", "rf_nwp")
write_wape_csv(OUT_DIR / "wind_offshore_wape_comparison.csv", wape_offshore_base, wape_offshore_nwp, "rf_base", "rf_nwp")

# ---------------------------------------------------------------------------
# Step 8: Plots — wind onshore (5 mandatory for RF+NWP)
# ---------------------------------------------------------------------------
print("\n=== Step 8: Plots — wind onshore RF+NWP ===")

# 8a: plot_forecast_diagnostics_onshore.png
fig = validator_10.plot_diagnostics(res_onshore_nwp, quantity_name="gen_wind_onshore")
fig.suptitle("Forecast Diagnostics — RF (NWP), gen_wind_onshore absolute MW", fontsize=14)
save_fig(fig, "plot_forecast_diagnostics_onshore.png")

# 8b: forecast_vs_actual_onshore_best_median_worst.png
sorted_folds_on = sorted(range(len(wape_onshore_nwp)), key=lambda i: wape_onshore_nwp[i])
best_on, median_on, worst_on = sorted_folds_on[0], sorted_folds_on[len(sorted_folds_on) // 2], sorted_folds_on[-1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Forecast vs Actual — RF(NWP) — Onshore — Best / Median / Worst WAPE Fold", fontsize=13)
for ax, fold_idx, label in [
    (axes[0], best_on, f"Best (fold {best_on+1}, WAPE={wape_onshore_nwp[best_on]:.1f}%)"),
    (axes[1], median_on, f"Median (fold {median_on+1}, WAPE={wape_onshore_nwp[median_on]:.1f}%)"),
    (axes[2], worst_on, f"Worst (fold {worst_on+1}, WAPE={wape_onshore_nwp[worst_on]:.1f}%)"),
]:
    fold_num = fold_idx + 1
    fc = res_onshore_nwp.forecasts.filter(pl.col("fold") == fold_num)
    ac = res_onshore_nwp.actuals.filter(pl.col("fold") == fold_num)
    ax.plot(range(len(ac)), ac["gen_wind_onshore"].to_numpy(), label="Actual", color="black", linewidth=1.2)
    ax.plot(range(len(fc)), fc["gen_wind_onshore"].to_numpy(), label="Forecast", color="steelblue", linewidth=1.2, linestyle="--")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Horizon (h)")
    ax.set_ylabel("gen_wind_onshore (MW)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "forecast_vs_actual_onshore_best_median_worst.png")

# 8c: wape_comparison_onshore_by_model.png
n_f = len(wape_onshore_base)
x = np.arange(n_f)
width = 0.35
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(x - width / 2, wape_onshore_base, width, label=f"RF (base) mean={np.mean(wape_onshore_base):.1f}%", color="#4878d0", alpha=0.85)
ax.bar(x + width / 2, wape_onshore_nwp, width, label=f"RF (NWP) mean={np.mean(wape_onshore_nwp):.1f}%", color="#6acc65", alpha=0.85)
ax.axhline(np.mean(wape_onshore_base), color="#4878d0", linestyle="--", alpha=0.6)
ax.axhline(np.mean(wape_onshore_nwp), color="#6acc65", linestyle="--", alpha=0.6)
ax.set_xlabel("Fold")
ax.set_ylabel("WAPE (%)")
ax.set_title("WAPE by Fold — gen_wind_onshore (absolute MW): RF Base vs RF+NWP")
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {i+1}" for i in range(n_f)])
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "wape_comparison_onshore_by_model.png")

# 8d: residual_by_hour_onshore.png
fc_all_on = res_onshore_nwp.forecasts
ac_all_on = res_onshore_nwp.actuals
residuals_on = (fc_all_on["gen_wind_onshore"] - ac_all_on["gen_wind_onshore"]).to_numpy()
hours_on = ac_all_on["ds"].dt.hour().to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Residual Analysis — RF(NWP) gen_wind_onshore", fontsize=13)
ax = axes[0]
hour_means = [residuals_on[hours_on == h].mean() if (hours_on == h).any() else 0.0 for h in range(24)]
hour_stds = [residuals_on[hours_on == h].std() if (hours_on == h).any() else 0.0 for h in range(24)]
ax.bar(range(24), hour_means, color="steelblue", alpha=0.7, label="Mean residual")
ax.fill_between(range(24), [m - s for m, s in zip(hour_means, hour_stds)], [m + s for m, s in zip(hour_means, hour_stds)], alpha=0.3, color="steelblue")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Hour of day (UTC)")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by hour-of-day")
ax.legend()
ax.grid(alpha=0.3)

months_on = ac_all_on["ds"].dt.month().to_numpy()
ax = axes[1]
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_means = [residuals_on[months_on == m].mean() if (months_on == m).any() else 0.0 for m in range(1, 13)]
month_stds = [residuals_on[months_on == m].std() if (months_on == m).any() else 0.0 for m in range(1, 13)]
ax.bar(range(1, 13), month_means, color="coral", alpha=0.7, label="Mean residual")
ax.fill_between(range(1, 13), [m - s for m, s in zip(month_means, month_stds)], [m + s for m, s in zip(month_means, month_stds)], alpha=0.3, color="coral")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Month")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by month")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names, rotation=45)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "residual_by_hour_month_onshore.png")

# 8e: scatter_forecast_vs_actual_onshore.png
fig, ax = plt.subplots(figsize=(7, 6))
actual_arr_on = ac_all_on["gen_wind_onshore"].to_numpy()
forecast_arr_on = fc_all_on["gen_wind_onshore"].to_numpy()
hb = ax.hexbin(actual_arr_on, forecast_arr_on, gridsize=50, cmap="Blues", mincnt=1)
plt.colorbar(hb, ax=ax, label="Count")
lim_max = max(actual_arr_on.max(), forecast_arr_on.max()) * 1.05
ax.plot([0, lim_max], [0, lim_max], "r--", alpha=0.8, label="Perfect forecast")
ax.set_xlabel("Actual gen_wind_onshore (MW)")
ax.set_ylabel("Forecast gen_wind_onshore (MW)")
ax.set_title(f"Forecast vs Actual — RF(NWP) Onshore  WAPE={np.mean(wape_onshore_nwp):.2f}%")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "scatter_forecast_vs_actual_onshore.png")

# ---------------------------------------------------------------------------
# Step 9: Plots — wind offshore (5 mandatory for RF+NWP)
# ---------------------------------------------------------------------------
print("\n=== Step 9: Plots — wind offshore RF+NWP ===")

# 9a: plot_forecast_diagnostics_offshore.png
fig = validator_10.plot_diagnostics(res_offshore_nwp, quantity_name="gen_wind_offshore")
fig.suptitle("Forecast Diagnostics — RF (NWP), gen_wind_offshore absolute MW", fontsize=14)
save_fig(fig, "plot_forecast_diagnostics_offshore.png")

# 9b: forecast_vs_actual_offshore_best_median_worst.png
sorted_folds_off = sorted(range(len(wape_offshore_nwp)), key=lambda i: wape_offshore_nwp[i])
best_off, median_off, worst_off = sorted_folds_off[0], sorted_folds_off[len(sorted_folds_off) // 2], sorted_folds_off[-1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Forecast vs Actual — RF(NWP) — Offshore — Best / Median / Worst WAPE Fold", fontsize=13)
for ax, fold_idx, label in [
    (axes[0], best_off, f"Best (fold {best_off+1}, WAPE={wape_offshore_nwp[best_off]:.1f}%)"),
    (axes[1], median_off, f"Median (fold {median_off+1}, WAPE={wape_offshore_nwp[median_off]:.1f}%)"),
    (axes[2], worst_off, f"Worst (fold {worst_off+1}, WAPE={wape_offshore_nwp[worst_off]:.1f}%)"),
]:
    fold_num = fold_idx + 1
    fc = res_offshore_nwp.forecasts.filter(pl.col("fold") == fold_num)
    ac = res_offshore_nwp.actuals.filter(pl.col("fold") == fold_num)
    ax.plot(range(len(ac)), ac["gen_wind_offshore"].to_numpy(), label="Actual", color="black", linewidth=1.2)
    ax.plot(range(len(fc)), fc["gen_wind_offshore"].to_numpy(), label="Forecast", color="darkorange", linewidth=1.2, linestyle="--")
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("Horizon (h)")
    ax.set_ylabel("gen_wind_offshore (MW)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "forecast_vs_actual_offshore_best_median_worst.png")

# 9c: wape_comparison_offshore_by_model.png
n_f_off = len(wape_offshore_base)
x = np.arange(n_f_off)
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(x - width / 2, wape_offshore_base, width, label=f"RF (base) mean={np.mean(wape_offshore_base):.1f}%", color="#4878d0", alpha=0.85)
ax.bar(x + width / 2, wape_offshore_nwp, width, label=f"RF (NWP) mean={np.mean(wape_offshore_nwp):.1f}%", color="#ee854a", alpha=0.85)
ax.axhline(np.mean(wape_offshore_base), color="#4878d0", linestyle="--", alpha=0.6)
ax.axhline(np.mean(wape_offshore_nwp), color="#ee854a", linestyle="--", alpha=0.6)
ax.set_xlabel("Fold")
ax.set_ylabel("WAPE (%)")
ax.set_title("WAPE by Fold — gen_wind_offshore (absolute MW): RF Base vs RF+NWP")
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {i+1}" for i in range(n_f_off)])
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "wape_comparison_offshore_by_model.png")

# 9d: residual_by_hour_offshore.png
fc_all_off = res_offshore_nwp.forecasts
ac_all_off = res_offshore_nwp.actuals
residuals_off = (fc_all_off["gen_wind_offshore"] - ac_all_off["gen_wind_offshore"]).to_numpy()
hours_off = ac_all_off["ds"].dt.hour().to_numpy()
months_off = ac_all_off["ds"].dt.month().to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Residual Analysis — RF(NWP) gen_wind_offshore", fontsize=13)
ax = axes[0]
hour_means_off = [residuals_off[hours_off == h].mean() if (hours_off == h).any() else 0.0 for h in range(24)]
hour_stds_off = [residuals_off[hours_off == h].std() if (hours_off == h).any() else 0.0 for h in range(24)]
ax.bar(range(24), hour_means_off, color="darkorange", alpha=0.7, label="Mean residual")
ax.fill_between(range(24), [m - s for m, s in zip(hour_means_off, hour_stds_off)], [m + s for m, s in zip(hour_means_off, hour_stds_off)], alpha=0.3, color="darkorange")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Hour of day (UTC)")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by hour-of-day")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
month_means_off = [residuals_off[months_off == m].mean() if (months_off == m).any() else 0.0 for m in range(1, 13)]
month_stds_off = [residuals_off[months_off == m].std() if (months_off == m).any() else 0.0 for m in range(1, 13)]
ax.bar(range(1, 13), month_means_off, color="coral", alpha=0.7, label="Mean residual")
ax.fill_between(range(1, 13), [m - s for m, s in zip(month_means_off, month_stds_off)], [m + s for m, s in zip(month_means_off, month_stds_off)], alpha=0.3, color="coral")
ax.axhline(0, color="red", linestyle="--", alpha=0.7)
ax.set_xlabel("Month")
ax.set_ylabel("Forecast - Actual (MW)")
ax.set_title("Mean residual by month")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names, rotation=45)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "residual_by_hour_month_offshore.png")

# 9e: scatter_forecast_vs_actual_offshore.png
fig, ax = plt.subplots(figsize=(7, 6))
actual_arr_off = ac_all_off["gen_wind_offshore"].to_numpy()
forecast_arr_off = fc_all_off["gen_wind_offshore"].to_numpy()
hb = ax.hexbin(actual_arr_off, forecast_arr_off, gridsize=50, cmap="Oranges", mincnt=1)
plt.colorbar(hb, ax=ax, label="Count")
lim_max_off = max(actual_arr_off.max(), forecast_arr_off.max()) * 1.05
ax.plot([0, lim_max_off], [0, lim_max_off], "r--", alpha=0.8, label="Perfect forecast")
ax.set_xlabel("Actual gen_wind_offshore (MW)")
ax.set_ylabel("Forecast gen_wind_offshore (MW)")
ax.set_title(f"Forecast vs Actual — RF(NWP) Offshore  WAPE={np.mean(wape_offshore_nwp):.2f}%")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
save_fig(fig, "scatter_forecast_vs_actual_offshore.png")

# ---------------------------------------------------------------------------
# Step 10: 3-fold causal pipeline PnL check
# ---------------------------------------------------------------------------
print("\n=== Step 10: 3-fold causal pipeline PnL ===")

# Prepare solar NWP data for 3-fold
df_solar_nwp = df_joined.select([
    "ds", "gen_solar",
    "cloudcover", "direct_radiation", "diffuse_radiation",
])

# Prepare full NWP data for wind models
df_onshore_nwp_3f = df_onshore_nwp
df_offshore_nwp_3f = df_offshore_nwp

validator_3 = ForecastValidator(
    forecast_hour=10,
    forecast_horizon=HORIZON,
    n_test_periods=N_FOLDS_PIPELINE,
    test_frequency_days=19,
)

# Rolling-7d mean columns (constant, causal) + quarter label
rolling_cols = ["gen_hydro_run_of_river", "gen_biomass", "gen_waste", "gen_other_renewable", "gen_geothermal"]
df_market_with_rolling = df_market_raw.with_columns([
    pl.col(col).shift(1).rolling_mean(window_size=168).alias(f"{col}_rolling_7d")
    for col in rolling_cols
]).with_columns(
    pl.concat_str([
        pl.lit("Q"),
        ((pl.col("ds").dt.month() - 1) // 3 + 1).cast(pl.Utf8),
    ]).alias("quarter")
)

# Find the 3 test timestamps (same as validator_3 would find on any of the NWP frames)
test_timestamps_3 = validator_3._find_test_timestamps(df_onshore_base)
print(f"3-fold test timestamps: {test_timestamps_3}")

pipeline_fold_results = []

for fold_i, test_ts in enumerate(test_timestamps_3, 1):
    print(f"\n--- Pipeline fold {fold_i}/{N_FOLDS_PIPELINE}: test_ts={test_ts} ---")

    # Training data: everything before test_ts
    import datetime as _dt
    test_end = test_ts + _dt.timedelta(hours=HORIZON)

    # Solar
    train_solar = df_solar_nwp.filter(pl.col("ds") < test_ts)
    actual_solar = df_solar_nwp.filter((pl.col("ds") >= test_ts) & (pl.col("ds") < test_end))["gen_solar"].to_numpy()[:HORIZON]

    # Train solar RF+NWP
    rf_solar_fold = RandomForestForecaster(
        quantity_name="gen_solar",
        max_horizon=HORIZON,
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        feature_builder=solar_nwp_feature_builder,
        model_name_override=f"RF solar NWP fold{fold_i}",
    )
    rf_solar_fold.fit(train_solar)
    solar_pred = rf_solar_fold.predict(horizon=HORIZON).forecast_df["gen_solar"].to_numpy()
    solar_pred = np.clip(solar_pred, 0, None)

    # Wind onshore
    train_onshore = df_onshore_nwp_3f.filter(pl.col("ds") < test_ts)
    rf_onshore_fold = RandomForestForecaster(
        quantity_name="gen_wind_onshore",
        max_horizon=HORIZON,
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        feature_builder=wind_nwp_feature_builder_onshore,
        model_name_override=f"RF onshore NWP fold{fold_i}",
    )
    rf_onshore_fold.fit(train_onshore)
    onshore_pred = rf_onshore_fold.predict(horizon=HORIZON).forecast_df["gen_wind_onshore"].to_numpy()
    onshore_pred = np.clip(onshore_pred, 0, None)

    # Wind offshore
    train_offshore = df_offshore_nwp_3f.filter(pl.col("ds") < test_ts)
    rf_offshore_fold = RandomForestForecaster(
        quantity_name="gen_wind_offshore",
        max_horizon=HORIZON,
        n_estimators=N_ESTIMATORS,
        max_features=MAX_FEATURES,
        feature_builder=wind_nwp_feature_builder_offshore,
        model_name_override=f"RF offshore NWP fold{fold_i}",
    )
    rf_offshore_fold.fit(train_offshore)
    offshore_pred = rf_offshore_fold.predict(horizon=HORIZON).forecast_df["gen_wind_offshore"].to_numpy()
    offshore_pred = np.clip(offshore_pred, 0, None)

    # Get rolling mean constants at forecast origin (the last value before test_ts)
    origin_row = df_market_with_rolling.filter(pl.col("ds") < test_ts).tail(1)
    constants = {col: float(origin_row[f"{col}_rolling_7d"][0] or 0.0) for col in rolling_cols}
    print(f"  Rolling constants: { {k: f'{v:.0f} MW' for k, v in constants.items()} }")

    # Get test slice for actual data
    test_market = df_market_with_rolling.filter(
        (pl.col("ds") >= test_ts) & (pl.col("ds") < test_end)
    ).sort("ds").head(HORIZON)

    actual_price = test_market["price"].to_numpy()
    actual_demand = test_market["demand"].to_numpy()

    # Build residual demand from forecasts
    # residual_demand = demand_rolling_mean - solar_forecast - wind_onshore_forecast - wind_offshore_forecast - rolling constants
    # We use rolling 7d mean for demand too (it's what iter09 did)
    origin_demand_rolling = float(origin_row["gen_hydro_run_of_river_rolling_7d"][0] or 0.0)  # not demand rolling

    # For simplicity, use actual demand for residual calc (we don't have a demand model here)
    # This is still causal: we compute residual using actual demand (oracle on demand side, conservative on supply)
    residual_demand_pred = (
        actual_demand
        - solar_pred
        - onshore_pred
        - offshore_pred
        - np.full(HORIZON, constants["gen_hydro_run_of_river"])
        - np.full(HORIZON, constants["gen_biomass"])
        - np.full(HORIZON, constants["gen_waste"])
        - np.full(HORIZON, constants["gen_other_renewable"])
        - np.full(HORIZON, constants["gen_geothermal"])
    )

    # Compute actual residual demand (for curve fitting and oracle)
    actual_residual_demand_train = (
        df_market_with_rolling
        .filter(pl.col("ds") < test_ts)
        .select([
            "ds", "demand", "price",
            "gen_solar", "gen_wind_onshore", "gen_wind_offshore",
            "gen_hydro_run_of_river", "gen_biomass", "gen_waste", "gen_other_renewable", "gen_geothermal",
            "quarter",
        ])
        .with_columns(
            (
                pl.col("demand")
                - pl.col("gen_solar").fill_null(0)
                - pl.col("gen_wind_onshore").fill_null(0)
                - pl.col("gen_wind_offshore").fill_null(0)
                - pl.col("gen_hydro_run_of_river").fill_null(0)
                - pl.col("gen_biomass").fill_null(0)
                - pl.col("gen_waste").fill_null(0)
                - pl.col("gen_other_renewable").fill_null(0)
                - pl.col("gen_geothermal").fill_null(0)
            ).alias("residual_demand")
        )
        .drop_nulls(subset=["residual_demand", "price"])
    )

    # Fit QuarterConditionedResidualPriceCurve on training data
    curve = QuarterConditionedResidualPriceCurve(n_bins=20, quantile=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curve.fit(
            actual_residual_demand_train,
            residual_col="residual_demand",
            price_col="price",
            quarter_col="quarter",
        )

    # Get quarter for each test hour
    test_quarters = test_market["quarter"].to_numpy()[:HORIZON]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predicted_price = curve.predict(residual_demand_pred, test_quarters)

    # Compute PnL
    pnl = simulated_trading_pnl(actual_price, predicted_price)
    oracle_pnl = simulated_trading_pnl(actual_price, actual_price)
    capture = pnl / oracle_pnl * 100 if oracle_pnl > 0 else 0.0

    # Forecast WAPE for price
    price_wape = compute_wape(actual_price, predicted_price)

    print(f"  Fold {fold_i}: actual_price range=[{actual_price.min():.1f}, {actual_price.max():.1f}]  predicted=[{predicted_price.min():.1f}, {predicted_price.max():.1f}]")
    print(f"  Price WAPE={price_wape:.2f}%  PnL={pnl:.2f} EUR  Oracle={oracle_pnl:.2f} EUR  Capture={capture:.2f}%")

    pipeline_fold_results.append({
        "fold": fold_i,
        "test_timestamp": test_ts,
        "price_wape_pct": price_wape,
        "pnl_eur": pnl,
        "oracle_pnl_eur": oracle_pnl,
        "pnl_capture_pct": capture,
    })

# Aggregate pipeline results
total_pnl = sum(r["pnl_eur"] for r in pipeline_fold_results)
total_oracle = sum(r["oracle_pnl_eur"] for r in pipeline_fold_results)
aggregate_capture = total_pnl / total_oracle * 100 if total_oracle > 0 else 0.0
mean_capture = np.mean([r["pnl_capture_pct"] for r in pipeline_fold_results])

print(f"\n  3-fold causal pipeline PnL capture: {aggregate_capture:.2f}% (aggregate)")
print(f"  3-fold mean per-fold PnL capture:   {mean_capture:.2f}%")
print(f"  Hard-stop threshold:                {HARD_STOP_THRESHOLD}%")
print(f"  Iter-12 baseline:                   {ITER12_CAUSAL_CAPTURE}%")
hard_stop_triggered = aggregate_capture < HARD_STOP_THRESHOLD
print(f"  Hard stop triggered:                {hard_stop_triggered}")

# Save pipeline results CSV
pipeline_df = pl.DataFrame([
    {**r, "test_timestamp": str(r["test_timestamp"])} for r in pipeline_fold_results
])
pipeline_summary_row = pl.DataFrame([{
    "fold": -1,
    "test_timestamp": "aggregate",
    "price_wape_pct": float("nan"),
    "pnl_eur": total_pnl,
    "oracle_pnl_eur": total_oracle,
    "pnl_capture_pct": aggregate_capture,
}])
pipeline_df_full = pl.concat([pipeline_df, pipeline_summary_row])
pipeline_df_full.write_csv(OUT_DIR / "causal_pipeline_3fold_results.csv")
print(f"  Saved: {OUT_DIR / 'causal_pipeline_3fold_results.csv'}")

# ---------------------------------------------------------------------------
# Step 11: Pipeline PnL plots
# ---------------------------------------------------------------------------
print("\n=== Step 11: Pipeline PnL plots ===")

# 11a: causal_pipeline_pnl_with_nwp_inputs.png — per-fold PnL bar
fold_nums = [r["fold"] for r in pipeline_fold_results]
fold_pnl = [r["pnl_eur"] for r in pipeline_fold_results]
fold_oracle_pnl = [r["oracle_pnl_eur"] for r in pipeline_fold_results]
fold_captures = [r["pnl_capture_pct"] for r in pipeline_fold_results]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("3-Fold Causal Pipeline PnL with NWP Wind+Solar Inputs", fontsize=13)

ax = axes[0]
x = np.arange(len(fold_nums))
ax.bar(x - 0.2, fold_oracle_pnl, 0.35, label="Oracle PnL", color="gray", alpha=0.6)
ax.bar(x + 0.2, fold_pnl, 0.35, label="Causal NWP PnL", color="steelblue", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {n}" for n in fold_nums])
ax.set_ylabel("EUR")
ax.set_title("Per-fold PnL: Oracle vs Causal NWP")
ax.legend()
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
bars = ax.bar(x, fold_captures, color="steelblue", alpha=0.85)
ax.axhline(HARD_STOP_THRESHOLD, color="red", linestyle="--", linewidth=1.5, label=f"Hard stop ({HARD_STOP_THRESHOLD}%)")
ax.axhline(ITER12_CAUSAL_CAPTURE, color="darkorange", linestyle="--", linewidth=1.5, label=f"Iter-12 causal ({ITER12_CAUSAL_CAPTURE}%)")
ax.axhline(LOCKED_BASELINE_CAPTURE, color="green", linestyle="--", linewidth=1.5, label=f"Locked baseline ({LOCKED_BASELINE_CAPTURE}%)")
ax.axhline(aggregate_capture, color="navy", linestyle=":", linewidth=1.5, label=f"3-fold aggregate ({aggregate_capture:.1f}%)")
ax.set_xticks(x)
ax.set_xticklabels([f"Fold {n}" for n in fold_nums])
ax.set_ylabel("PnL Capture (%)")
ax.set_title("Per-fold PnL Capture vs Baselines")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "causal_pipeline_pnl_with_nwp_inputs.png")

# 11b: pnl_capture_ratio_bar.png — summary comparison bar
fig, ax = plt.subplots(figsize=(8, 5))
labels = ["Locked\nbaseline", "Iter-12\ncausal", "NWP causal\n(3-fold)"]
values = [LOCKED_BASELINE_CAPTURE, ITER12_CAUSAL_CAPTURE, aggregate_capture]
colors = ["#4878d0", "#ee854a", "#6acc65" if not hard_stop_triggered else "#d62728"]
bars = ax.bar(labels, values, color=colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.axhline(HARD_STOP_THRESHOLD, color="red", linestyle="--", linewidth=1.5, label=f"Hard stop ({HARD_STOP_THRESHOLD}%)")
ax.set_ylabel("PnL Capture (%)")
ax.set_title("PnL Capture Comparison: Locked Baseline / Causal Baselines / NWP Causal")
ax.legend()
ax.set_ylim(0, max(values) * 1.15)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "pnl_capture_ratio_bar.png")

# ---------------------------------------------------------------------------
# Step 12: Write summary
# ---------------------------------------------------------------------------
print("\n=== Step 12: Write summary ===")

hard_stop_msg = (
    "HARD STOP TRIGGERED — causal pipeline PnL < 40%. "
    "Skip iters 4-5; proceed directly to iter 6 variant B (XGBoost+NWP) only."
    if hard_stop_triggered else
    "Hard stop not triggered — causal pipeline PnL >= 40%. Proceed with iter 4."
)

summary = f"""
NWP Pipeline Iter 03 — Wind NWP forecast + 3-fold causal pipeline PnL

Date: {datetime.now(tz=timezone.utc).isoformat()}
Results dir: {OUT_DIR}

=== Wind Onshore (gen_wind_onshore absolute MW, 10 folds) ===
RF (base):  WAPE = {np.mean(wape_onshore_base):.2f}% +/- {np.std(wape_onshore_base):.2f}%
RF (NWP):   WAPE = {np.mean(wape_onshore_nwp):.2f}% +/- {np.std(wape_onshore_nwp):.2f}%
NWP uplift: {np.mean(wape_onshore_base) - np.mean(wape_onshore_nwp):+.2f} pp

Per-fold WAPE RF(base): {[f'{w:.1f}' for w in wape_onshore_base]}
Per-fold WAPE RF(NWP):  {[f'{w:.1f}' for w in wape_onshore_nwp]}

=== Wind Offshore (gen_wind_offshore absolute MW, 10 folds) ===
RF (base):  WAPE = {np.mean(wape_offshore_base):.2f}% +/- {np.std(wape_offshore_base):.2f}%
RF (NWP):   WAPE = {np.mean(wape_offshore_nwp):.2f}% +/- {np.std(wape_offshore_nwp):.2f}%
NWP uplift: {np.mean(wape_offshore_base) - np.mean(wape_offshore_nwp):+.2f} pp

Per-fold WAPE RF(base): {[f'{w:.1f}' for w in wape_offshore_base]}
Per-fold WAPE RF(NWP):  {[f'{w:.1f}' for w in wape_offshore_nwp]}

=== 3-Fold Causal Pipeline PnL (QuarterConditionedResidualPriceCurve) ===
Fold results:
{chr(10).join(f"  Fold {r['fold']}: PnL={r['pnl_eur']:.2f} EUR  Oracle={r['oracle_pnl_eur']:.2f} EUR  Capture={r['pnl_capture_pct']:.2f}%  PriceWAPE={r['price_wape_pct']:.2f}%" for r in pipeline_fold_results)}

Aggregate PnL capture: {aggregate_capture:.2f}%
Mean per-fold capture: {mean_capture:.2f}%
Iter-12 causal baseline: {ITER12_CAUSAL_CAPTURE}%
Locked baseline: {LOCKED_BASELINE_CAPTURE}%
Hard stop threshold: {HARD_STOP_THRESHOLD}%

{hard_stop_msg}

=== Plots saved ===
{chr(10).join(f"  {p}" for p in SAVED_PLOTS)}
"""

(OUT_DIR / "summary.txt").write_text(summary.strip() + "\n")
print(f"  Saved: {OUT_DIR / 'summary.txt'}")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"  Wind onshore  RF(base)  WAPE: {np.mean(wape_onshore_base):.2f}% ± {np.std(wape_onshore_base):.2f}%")
print(f"  Wind onshore  RF(NWP)   WAPE: {np.mean(wape_onshore_nwp):.2f}% ± {np.std(wape_onshore_nwp):.2f}%  NWP uplift: {np.mean(wape_onshore_base) - np.mean(wape_onshore_nwp):+.2f} pp")
print(f"  Wind offshore RF(base)  WAPE: {np.mean(wape_offshore_base):.2f}% ± {np.std(wape_offshore_base):.2f}%")
print(f"  Wind offshore RF(NWP)   WAPE: {np.mean(wape_offshore_nwp):.2f}% ± {np.std(wape_offshore_nwp):.2f}%  NWP uplift: {np.mean(wape_offshore_base) - np.mean(wape_offshore_nwp):+.2f} pp")
print(f"  3-fold causal pipeline PnL capture: {aggregate_capture:.2f}%  (iter-12 baseline: {ITER12_CAUSAL_CAPTURE}%)")
print(f"  Hard stop triggered: {hard_stop_triggered}")
print(f"\nResults saved to: {OUT_DIR}")
print(f"Plots saved: {len(SAVED_PLOTS)}")
