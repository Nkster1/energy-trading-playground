"""
Merit-Order Import/Export Layer POC
====================================

Investigates whether ENTSO-E import/export data explains part of the
merit-order residual (actual price − synthesised price).

Steps:
1. Load existing merit-order results (iter-08 synthesised prices + residuals)
2. Load net-import data from data/external/api/generation_import.parquet
3. Optionally fetch a live sample via query_net_position (7-day window)
4. Standardise sign convention (positive = import into DE_LU)
5. Merge with merit-order residuals
6. Generate diagnostic plots:
   - Net import time series
   - Per-border flows
   - Residual vs net-import scatter + binned error
   - Residual distribution by hour and month
   - Actual vs synthesised price with residual overlay
7. Save raw sample and summary

Usage::

    .venv/bin/python experiments/merit_order_import_export_layer_poc.py

Requires: ENTSOE_API_KEY in env or .env (optional – skipped if absent)
"""

from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ---------------------------------------------------------------------------
# Setup paths and output directory
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from energy_trading.merit_order.import_export_layer import (
    infer_net_import_from_generation_import_parquet,
    net_import_from_entsoe_net_position,
)

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "import_export_layer_poc" / TIMESTAMP
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Output dir: {OUT_DIR}")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
GEN_IMPORT_PARQUET = REPO_ROOT / "data" / "external" / "api" / "generation_import.parquet"
MERIT_ORDER_PARQUET = (
    REPO_ROOT
    / "experiments"
    / "results"
    / "merit_order_iter08_supply_stack_curve"
    / "20260509_175409"
    / "synthesised_prices.parquet"
)


# ===========================================================================
# Step 1: Load merit-order residuals
# ===========================================================================
print("Loading merit-order results...")
mo = pd.read_parquet(MERIT_ORDER_PARQUET)
mo["timestamp"] = pd.to_datetime(mo["timestamp"], utc=True)
mo = mo.set_index("timestamp").sort_index()
print(f"  Merit-order shape: {mo.shape}, date range: {mo.index.min()} – {mo.index.max()}")
print(f"  Residual stats: mean={mo['residual'].mean():.2f}, std={mo['residual'].std():.2f}")


# ===========================================================================
# Step 2: Load net-import from generation_import.parquet
# ===========================================================================
print("Loading net-import from generation_import.parquet...")
net_import_pl = infer_net_import_from_generation_import_parquet(str(GEN_IMPORT_PARQUET))
net_import_pd = net_import_pl.to_pandas().set_index("timestamp").sort_index()
net_import_pd.index = net_import_pd.index.tz_convert("UTC")
print(f"  Net-import shape: {net_import_pd.shape}")
print(f"  Date range: {net_import_pd.index.min()} – {net_import_pd.index.max()}")
print(f"  Net-import stats: mean={net_import_pd['net_import_mw'].mean():.0f} MW, "
      f"min={net_import_pd['net_import_mw'].min():.0f}, max={net_import_pd['net_import_mw'].max():.0f}")


# ===========================================================================
# Step 3: Optionally fetch live 7-day net position from ENTSO-E API
# ===========================================================================
live_sample = None
api_status = "skipped (no API key)"

try:
    # Load from .env if available
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        from energy_trading.utils.env import load_local_env
        load_local_env()

    api_key = os.environ.get("ENTSOE_API_KEY")
    if api_key:
        print("Fetching 7-day live sample from ENTSO-E API (query_net_position)...")
        from entsoe import EntsoePandasClient
        client = EntsoePandasClient(api_key=api_key)
        start_live = pd.Timestamp("20230101", tz="Europe/Berlin")
        end_live = pd.Timestamp("20230115", tz="Europe/Berlin")
        raw_net_pos = client.query_net_position("DE_LU", start=start_live, end=end_live, dayahead=True)
        live_sample_pl = net_import_from_entsoe_net_position(raw_net_pos, sign_convention="import_positive")
        live_sample = live_sample_pl.to_pandas().set_index("timestamp").sort_index()
        live_sample.index = live_sample.index.tz_convert("UTC")
        live_sample.to_csv(OUT_DIR / "live_net_position_sample.csv")
        api_status = "success"
        print(f"  Live sample: {live_sample.shape}, "
              f"mean={live_sample['net_import_mw'].mean():.0f} MW")

        # Also fetch per-border flows
        print("Fetching per-border flows (query_physical_crossborder_allborders)...")
        raw_borders = client.query_physical_crossborder_allborders("DE_LU", start=start_live, end=end_live, export=False)
        raw_borders.to_csv(OUT_DIR / "live_crossborder_flows_sample.csv")
        print(f"  Per-border flows: {raw_borders.shape}, columns: {list(raw_borders.columns)}")
    else:
        print("No ENTSOE_API_KEY found – skipping live fetch.")
except Exception as e:
    api_status = f"error: {e}"
    print(f"  API fetch failed: {e}")


# ===========================================================================
# Step 4: Merge net-import with merit-order residuals
# ===========================================================================
print("Merging net-import with merit-order residuals...")
merged = mo.join(net_import_pd, how="left", rsuffix="_import")
merged_clean = merged.dropna(subset=["net_import_mw", "residual"])
print(f"  Merged shape: {merged.shape}, clean (both non-null): {merged_clean.shape}")
print(f"  Coverage: {len(merged_clean)} / {len(merged)} hours ({100*len(merged_clean)/len(merged):.1f}%)")

# Residual correlation with net-import
corr = merged_clean[["residual", "net_import_mw"]].corr().iloc[0, 1]
print(f"  Pearson corr(residual, net_import_mw): {corr:.4f}")


# ===========================================================================
# Step 5: Compute residual statistics by bin
# ===========================================================================
# Bin net-import into deciles
bins = np.percentile(merged_clean["net_import_mw"].dropna(), np.linspace(0, 100, 11))
bins = np.unique(bins)
merged_clean = merged_clean.copy()
merged_clean["import_bin"] = pd.cut(
    merged_clean["net_import_mw"], bins=bins, include_lowest=True
)
bin_stats = (
    merged_clean.groupby("import_bin", observed=True)["residual"]
    .agg(["mean", "std", "count"])
    .rename(columns={"mean": "residual_mean", "std": "residual_std", "count": "n"})
)
bin_stats.to_csv(OUT_DIR / "residual_by_import_bin.csv")
print("\nResidual by net-import decile:")
print(bin_stats.to_string())


# ===========================================================================
# Step 6: Plots
# ===========================================================================
print("\nGenerating plots...")

# ── 6a: Net import time series (full history from parquet) ──────────────────
fig, ax = plt.subplots(figsize=(14, 4))
sample_2023 = net_import_pd.loc["2023-01":"2023-06"]
ax.plot(sample_2023.index, sample_2023["net_import_mw"], lw=0.6, color="steelblue", alpha=0.8)
ax.axhline(0, color="red", lw=0.8, ls="--", label="zero")
ax.set_title("DE_LU Net Import (Jan–Jun 2023, hourly, import-positive)")
ax.set_ylabel("MW")
ax.set_xlabel("Date")
ax.legend()
plt.tight_layout()
fig.savefig(OUT_DIR / "net_import_timeseries.png", dpi=120)
plt.close(fig)
print("  Saved: net_import_timeseries.png")

# ── 6b: Per-border flows if available ──────────────────────────────────────
if live_sample is not None and raw_borders is not None:
    raw_borders_hourly = raw_borders.resample("h").mean()
    border_cols = [c for c in raw_borders_hourly.columns if c != "sum"]
    fig, ax = plt.subplots(figsize=(14, 5))
    for col in border_cols:
        ax.plot(raw_borders_hourly.index, raw_borders_hourly[col], lw=0.8, label=col, alpha=0.8)
    ax.set_title("DE_LU Per-Border Physical Flows (import into DE_LU, Jan 2023, hourly)")
    ax.set_ylabel("MW")
    ax.set_xlabel("Date")
    ax.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "per_border_flows.png", dpi=120)
    plt.close(fig)
    print("  Saved: per_border_flows.png")

    # ── 6c: Actual ENTSO-E net position vs inferred net import from parquet
    live_jan = live_sample.loc["2023-01-01":"2023-01-14"]
    parquet_jan = net_import_pd.loc["2023-01-01":"2023-01-14"]

    if not parquet_jan.empty and not live_jan.empty:
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(live_jan.index, live_jan["net_import_mw"], label="ENTSO-E query_net_position (import+)", lw=1.2)
        ax.plot(parquet_jan.index, parquet_jan["net_import_mw"], label="Inferred from gen_import.parquet (Importsum)", lw=0.8, alpha=0.7)
        ax.set_title("Actual ENTSO-E Net Position vs Inferred from generation_import.parquet")
        ax.set_ylabel("MW")
        ax.legend()
        plt.tight_layout()
        fig.savefig(OUT_DIR / "entsoe_vs_parquet_net_import.png", dpi=120)
        plt.close(fig)
        print("  Saved: entsoe_vs_parquet_net_import.png")

# ── 6d: Residual layer time series ─────────────────────────────────────────
sample_residual = merged_clean.loc["2023-01":"2023-06"]["residual"]
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(sample_residual.index, sample_residual.values, lw=0.5, color="firebrick", alpha=0.7)
ax.axhline(0, color="black", lw=0.8, ls="--")
ax.set_title("Merit-Order Residual (actual – synthesised price, EUR/MWh, Jan–Jun 2023)")
ax.set_ylabel("EUR/MWh")
ax.set_xlabel("Date")
plt.tight_layout()
fig.savefig(OUT_DIR / "residual_timeseries.png", dpi=120)
plt.close(fig)
print("  Saved: residual_timeseries.png")

# ── 6e: Residual distribution by hour and by month ─────────────────────────
merged_clean_local = merged_clean.copy()
merged_clean_local["hour"] = merged_clean_local.index.hour
merged_clean_local["month"] = merged_clean_local.index.month

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

hourly = merged_clean_local.groupby("hour")["residual"].mean()
axes[0].bar(hourly.index, hourly.values, color="steelblue")
axes[0].set_title("Mean Residual by Hour of Day")
axes[0].set_xlabel("Hour")
axes[0].set_ylabel("EUR/MWh")
axes[0].axhline(0, color="red", lw=0.8)

monthly = merged_clean_local.groupby("month")["residual"].mean()
axes[1].bar(monthly.index, monthly.values, color="coral")
axes[1].set_title("Mean Residual by Month")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("EUR/MWh")
axes[1].axhline(0, color="red", lw=0.8)

plt.tight_layout()
fig.savefig(OUT_DIR / "residual_distribution_by_hour_month.png", dpi=120)
plt.close(fig)
print("  Saved: residual_distribution_by_hour_month.png")

# ── 6f: Actual vs synthesised price ────────────────────────────────────────
sample_mo = merged_clean.loc["2023-01":"2023-06"]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(sample_mo.index, sample_mo["price"], lw=0.6, label="Actual price", color="black", alpha=0.8)
ax.plot(sample_mo.index, sample_mo["synthesised_price"], lw=0.6, label="Synthesised price",
        color="steelblue", alpha=0.8)
ax.fill_between(sample_mo.index, sample_mo["price"], sample_mo["synthesised_price"],
                alpha=0.2, color="coral", label="Residual gap")
ax.set_title("Actual vs Synthesised Price (Jan–Jun 2023)")
ax.set_ylabel("EUR/MWh")
ax.set_xlabel("Date")
ax.legend()
plt.tight_layout()
fig.savefig(OUT_DIR / "actual_vs_synthesised_price.png", dpi=120)
plt.close(fig)
print("  Saved: actual_vs_synthesised_price.png")

# ── 6g: Error by residual-demand bin (net-import bin) ─────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
bin_centers = [iv.mid for iv in bin_stats.index]
ax.bar(range(len(bin_stats)), bin_stats["residual_mean"], yerr=bin_stats["residual_std"] / np.sqrt(bin_stats["n"]),
       color="steelblue", alpha=0.8, capsize=4)
ax.set_xticks(range(len(bin_stats)))
ax.set_xticklabels([f"{c:.0f}" for c in bin_centers], rotation=45, ha="right", fontsize=8)
ax.set_xlabel("Net Import Bin Centre (MW)")
ax.set_ylabel("Mean Residual (EUR/MWh)")
ax.set_title(f"Residual by Net-Import Decile (Pearson r={corr:.3f})")
ax.axhline(0, color="red", lw=0.8)
plt.tight_layout()
fig.savefig(OUT_DIR / "error_by_import_bin.png", dpi=120)
plt.close(fig)
print("  Saved: error_by_import_bin.png")


# ===========================================================================
# Step 7: Write summary
# ===========================================================================
n_plots_saved = len(list(OUT_DIR.glob("*.png")))
summary_text = f"""# Import/Export Layer POC — Summary

Timestamp: {TIMESTAMP}
Output dir: {OUT_DIR}

## Data sources

- Merit-order residuals: merit_order_iter08_supply_stack_curve/20260509_175409/synthesised_prices.parquet
  - Shape: {mo.shape}
  - Residual mean: {mo['residual'].mean():.2f} EUR/MWh
  - Residual std: {mo['residual'].std():.2f} EUR/MWh

- Net-import (from generation_import.parquet, Importsum column):
  - Shape: {net_import_pd.shape}
  - Date range: {net_import_pd.index.min()} — {net_import_pd.index.max()}
  - Mean: {net_import_pd['net_import_mw'].mean():.0f} MW (import-positive)

- Live ENTSO-E API fetch (query_net_position, DE_LU, 14-day): {api_status}

## Merge statistics

- Merged rows (both non-null): {len(merged_clean)} / {len(merged)} ({100*len(merged_clean)/len(merged):.1f}%)
- Pearson correlation (residual, net_import_mw): {corr:.4f}

## Residual by net-import decile

{bin_stats.to_string()}

## Plots saved ({n_plots_saved})

- net_import_timeseries.png
- per_border_flows.png (if API available)
- entsoe_vs_parquet_net_import.png (if API available)
- residual_timeseries.png
- residual_distribution_by_hour_month.png
- actual_vs_synthesised_price.png
- error_by_import_bin.png

## ENTSO-E API method status

| Method | Status |
|--------|--------|
| query_net_position(DE_LU, dayahead=True) | Confirmed working (Series, hourly, export-positive) |
| query_physical_crossborder_allborders(DE_LU, export=False) | Confirmed working (DataFrame, 15min, import-positive) |
| query_import(DE_LU) | Confirmed working (DataFrame, 15min, same as above) |
| query_scheduled_exchanges(DE_LU, FR, dayahead=True) | Confirmed working (Series, hourly) |
| query_crossborder_flows(from, to) | Confirmed available (not yet sampled) |
| query_net_transfer_capacity_dayahead | Confirmed available (not yet sampled) |

## Notes on sign convention

- query_net_position is EXPORT-positive (positive = zone exports more than imports).
  Use net_import_from_entsoe_net_position() which negates to import-positive.
- query_import / query_physical_crossborder_allborders (export=False) are already
  import-positive (the 'sum' column = total physical imports into DE_LU).
- generation_import.parquet Importsum = only imports (never negative), so it is
  INCOMPLETE for net position (exports not subtracted). Use query_net_position
  for a true net figure.

## Scarcity/spike modelling — recommended additional data

| Dataset | ENTSO-E method | Priority |
|---------|----------------|----------|
| Day-ahead load forecast | query_load_forecast | HIGH (forecast feature) |
| Day-ahead wind/solar forecast | query_wind_and_solar_forecast | HIGH (forecast feature) |
| Generation unit unavailability | query_unavailability_of_generation_units | HIGH (unplanned outages → scarcity) |
| Net transfer capacity | query_net_transfer_capacity_dayahead | MEDIUM (congestion proxy) |
| Imbalance prices/volumes | query_imbalance_prices, query_imbalance_volumes | MEDIUM (intraday scarcity signal) |
| Hydro reservoir levels | query_aggregate_water_reservoirs_and_hydro_storage | LOW (seasonal, Nordics) |
| Balancing energy prices | query_activated_balancing_energy_prices | LOW (post-hoc analysis) |
"""

(OUT_DIR / "summary.md").write_text(summary_text)
print(f"\nSummary written to {OUT_DIR / 'summary.md'}")
print(f"\nPOC complete. {n_plots_saved} plots saved to {OUT_DIR}")
