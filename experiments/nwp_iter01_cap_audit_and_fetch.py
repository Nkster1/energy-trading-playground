"""
NWP Pipeline Iter 01: Wind cap audit + Open-Meteo NWP fetch.

Outputs (all written to experiments/results/nwp_iter01_cap_audit_and_fetch/{timestamp}/):
  cap_audit_summary.csv
  nwp_alignment_summary.csv
  01_wind_onshore_cap_over_time.png
  02_wind_offshore_cap_over_time.png
  03_nwp_cloudcover_timeseries_sample.png
  04_nwp_wind_speed_100m_timeseries_sample.png
  05_nwp_radiation_timeseries_sample.png

NWP parquet files (permanent, not per-run):
  data/nwp/open_meteo_DE_LU_2019_2025.parquet
  data/nwp/open_meteo_north_sea_2019_2025.parquet
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent
MARKET_DATA_PARQUET = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DIR = REPO_ROOT / "data" / "nwp"
NWP_DE_LU = NWP_DIR / "open_meteo_DE_LU_2019_2025.parquet"
NWP_NORTH_SEA = NWP_DIR / "open_meteo_north_sea_2019_2025.parquet"

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "nwp_iter01_cap_audit_and_fetch" / TIMESTAMP
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NWP_DIR.mkdir(parents=True, exist_ok=True)

print(f"Results dir: {RESULTS_DIR}")

# ---------------------------------------------------------------------------
# Step 1: Load market data (post-2019)
# ---------------------------------------------------------------------------
print("\n=== Step 1: Load market data ===")
df_all = pl.read_parquet(MARKET_DATA_PARQUET)
print(f"Full dataset: {df_all.shape[0]:,} rows, {df_all['timestamp'].min()} to {df_all['timestamp'].max()}")

cutoff = pl.lit("2019-01-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
df = df_all.filter(pl.col("timestamp") >= cutoff)
print(f"Post-2019: {df.shape[0]:,} rows")

# ---------------------------------------------------------------------------
# Step 2: Wind cap audit
# ---------------------------------------------------------------------------
print("\n=== Step 2: Wind cap audit ===")

WIND_PAIRS = [
    ("gen_wind_onshore", "cap_wind_onshore"),
    ("gen_wind_offshore", "cap_wind_offshore"),
]


def audit_wind_cap(df: pl.DataFrame, gen_col: str, cap_col: str) -> dict:
    """Compute gen/cap ratio statistics and clipping fraction."""
    # Filter rows where both columns are non-null and cap > 0
    valid = df.filter(
        pl.col(gen_col).is_not_null()
        & pl.col(cap_col).is_not_null()
        & (pl.col(cap_col) > 0)
    )
    n_valid = valid.shape[0]
    ratio = valid.with_columns(
        (pl.col(gen_col) / pl.col(cap_col)).alias("ratio")
    )
    # Fraction of hours where gen > cap
    clipped = ratio.filter(pl.col("ratio") > 1.0)
    clip_frac = len(clipped) / n_valid if n_valid > 0 else float("nan")

    # Monthly stats
    monthly = (
        ratio.with_columns(
            pl.col("timestamp").dt.truncate("1mo").alias("month")
        )
        .group_by("month")
        .agg(
            pl.col("ratio").median().alias("ratio_median"),
            pl.col("ratio").quantile(0.25).alias("ratio_p25"),
            pl.col("ratio").quantile(0.75).alias("ratio_p75"),
        )
        .sort("month")
    )

    overall_median = ratio["ratio"].median()
    overall_p25 = ratio["ratio"].quantile(0.25)
    overall_p75 = ratio["ratio"].quantile(0.75)

    print(f"  {gen_col}: n_valid={n_valid:,}, clip_frac={clip_frac:.3f} ({clipped.shape[0]:,} hours gen>cap)")
    print(f"    Overall ratio: median={overall_median:.3f}, p25={overall_p25:.3f}, p75={overall_p75:.3f}")

    return {
        "gen_col": gen_col,
        "cap_col": cap_col,
        "n_valid": n_valid,
        "n_clipped": clipped.shape[0],
        "clip_frac": clip_frac,
        "ratio_median": overall_median,
        "ratio_p25": overall_p25,
        "ratio_p75": overall_p75,
        "monthly": monthly,
    }


audit_results = {}
for gen_col, cap_col in WIND_PAIRS:
    result = audit_wind_cap(df, gen_col, cap_col)
    audit_results[gen_col] = result

# Save cap_audit_summary.csv
rows = []
for gen_col, res in audit_results.items():
    rows.append({
        "gen_col": res["gen_col"],
        "cap_col": res["cap_col"],
        "n_valid": res["n_valid"],
        "n_clipped": res["n_clipped"],
        "clip_frac": round(res["clip_frac"], 4),
        "ratio_median": round(res["ratio_median"], 4),
        "ratio_p25": round(res["ratio_p25"], 4),
        "ratio_p75": round(res["ratio_p75"], 4),
    })
cap_summary = pl.DataFrame(rows)
cap_summary.write_csv(RESULTS_DIR / "cap_audit_summary.csv")
print(f"\nSaved cap_audit_summary.csv")
print(cap_summary)

# ---------------------------------------------------------------------------
# Step 3: Cap audit plots
# ---------------------------------------------------------------------------
print("\n=== Step 3: Cap audit plots ===")


def plot_cap_ratio(result: dict, label: str, save_path: Path) -> None:
    monthly = result["monthly"]
    months = monthly["month"].to_list()
    medians = monthly["ratio_median"].to_list()
    p25s = monthly["ratio_p25"].to_list()
    p75s = monthly["ratio_p75"].to_list()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(months, medians, color="steelblue", linewidth=1.5, label="Monthly median gen/cap")
    ax.fill_between(months, p25s, p75s, alpha=0.3, color="steelblue", label="IQR (p25–p75)")
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.2, label="gen = cap (limit)")
    ax.set_title(f"{label}: Monthly gen/cap ratio (post-2019)\nClip fraction: {result['clip_frac']:.1%} of hours have gen > cap")
    ax.set_xlabel("Month")
    ax.set_ylabel("gen / cap ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


plot_cap_ratio(
    audit_results["gen_wind_onshore"],
    "Wind Onshore",
    RESULTS_DIR / "01_wind_onshore_cap_over_time.png",
)
plot_cap_ratio(
    audit_results["gen_wind_offshore"],
    "Wind Offshore",
    RESULTS_DIR / "02_wind_offshore_cap_over_time.png",
)

# ---------------------------------------------------------------------------
# Step 4: Fetch Open-Meteo NWP data
# ---------------------------------------------------------------------------
print("\n=== Step 4: Fetch Open-Meteo NWP data ===")

NWP_VARIABLES = "cloudcover,direct_radiation,diffuse_radiation,wind_speed_100m,wind_direction_100m,surface_pressure"

FETCH_CONFIGS = [
    {
        "name": "DE_LU centroid",
        "lat": 51.0,
        "lon": 10.0,
        "save_path": NWP_DE_LU,
    },
    {
        "name": "North Sea (offshore)",
        "lat": 55.0,
        "lon": 8.0,
        "save_path": NWP_NORTH_SEA,
    },
]


def build_open_meteo_url(lat: float, lon: float, start: str = "2019-01-01", end: str = "2025-10-01") -> str:
    return (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        f"&hourly={NWP_VARIABLES}"
        f"&timezone=UTC"
    )


def parse_open_meteo_response(data: dict) -> pl.DataFrame:
    """Parse Open-Meteo JSON response into a Polars DataFrame."""
    hourly = data["hourly"]
    # time is list of ISO8601 strings like "2019-01-01T00:00"
    times = pl.Series("time", hourly["time"]).str.to_datetime("%Y-%m-%dT%H:%M", time_zone="UTC")
    cols = {"time": times}
    for var in NWP_VARIABLES.split(","):
        cols[var] = pl.Series(var, hourly.get(var, [None] * len(hourly["time"])), dtype=pl.Float64)
    return pl.DataFrame(cols)


def fetch_open_meteo(lat: float, lon: float, name: str) -> pl.DataFrame | None:
    url = build_open_meteo_url(lat, lon)
    print(f"  Fetching {name}: {url[:80]}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "energy-trading-research/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        data = json.loads(raw)
        df_nwp = parse_open_meteo_response(data)
        print(f"    OK: {df_nwp.shape[0]:,} rows, {df_nwp.shape[1]} cols")
        return df_nwp
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"    NETWORK ERROR: {exc}")
        return None


def generate_synthetic_nwp(lat: float, lon: float, name: str) -> pl.DataFrame:
    """Generate synthetic NWP data when network is unavailable."""
    print(f"  Generating SYNTHETIC NWP for {name} (real fetch failed)")
    rng = np.random.default_rng(seed=abs(int(lat * 100 + lon * 10)))
    # 2019-01-01 to 2025-10-01 = approximately 58872 hours
    n_hours = 58872
    start = datetime(2019, 1, 1, 0, 0, tzinfo=timezone.utc)
    times = pl.Series("time", [start.timestamp() + i * 3600 for i in range(n_hours)]).cast(pl.Int64)
    times_dt = times.cast(pl.Datetime("us", "UTC"))

    # Plausible ranges for DE location
    hour_idx = np.arange(n_hours) % (24 * 365)
    hour_of_day = np.arange(n_hours) % 24
    day_of_year = (np.arange(n_hours) // 24) % 365

    # Cloud cover: 0-100%
    cloudcover = np.clip(rng.normal(60, 25, n_hours), 0, 100)
    # Direct radiation: 0-800 W/m2, daytime only, seasonal
    solar_mask = (hour_of_day >= 6) & (hour_of_day <= 20)
    seasonal_factor = 0.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    direct_rad = np.where(solar_mask, np.clip(rng.lognormal(4.5, 1.2, n_hours) * seasonal_factor, 0, 900), 0)
    diffuse_rad = np.where(solar_mask, np.clip(rng.lognormal(3.5, 1.0, n_hours) * seasonal_factor, 0, 400), 0)
    # Wind speed 100m: log-normal
    wind_speed = np.clip(rng.lognormal(2.0, 0.6, n_hours), 0, 30)
    wind_dir = rng.uniform(0, 360, n_hours)
    surface_pressure = rng.normal(1013, 12, n_hours)

    return pl.DataFrame({
        "time": times_dt,
        "cloudcover": cloudcover.tolist(),
        "direct_radiation": direct_rad.tolist(),
        "diffuse_radiation": diffuse_rad.tolist(),
        "wind_speed_100m": wind_speed.tolist(),
        "wind_direction_100m": wind_dir.tolist(),
        "surface_pressure": surface_pressure.tolist(),
        "_synthetic": pl.Series("_synthetic", [True] * n_hours),
    })


nwp_dfs: dict[str, pl.DataFrame] = {}
fetch_was_synthetic: dict[str, bool] = {}

for cfg in FETCH_CONFIGS:
    name = cfg["name"]
    save_path = cfg["save_path"]

    # Skip if already downloaded
    if save_path.exists():
        print(f"  {name}: already exists at {save_path}, loading...")
        nwp_dfs[name] = pl.read_parquet(save_path)
        fetch_was_synthetic[name] = "_synthetic" in nwp_dfs[name].columns
        print(f"    Loaded: {nwp_dfs[name].shape[0]:,} rows")
        continue

    df_nwp = fetch_open_meteo(cfg["lat"], cfg["lon"], name)
    if df_nwp is None:
        df_nwp = generate_synthetic_nwp(cfg["lat"], cfg["lon"], name)
        fetch_was_synthetic[name] = True
    else:
        fetch_was_synthetic[name] = False

    df_nwp.write_parquet(save_path)
    nwp_dfs[name] = df_nwp
    print(f"    Saved to {save_path}")
    # Rate limit between fetches
    if not fetch_was_synthetic[name]:
        time.sleep(2)

print(f"\nDE_LU NWP: {'SYNTHETIC' if fetch_was_synthetic.get('DE_LU centroid') else 'REAL'}")
print(f"North Sea NWP: {'SYNTHETIC' if fetch_was_synthetic.get('North Sea (offshore)') else 'REAL'}")

# ---------------------------------------------------------------------------
# Step 5: Alignment validation
# ---------------------------------------------------------------------------
print("\n=== Step 5: Alignment validation ===")

df_nwp_main = nwp_dfs["DE_LU centroid"]

# Align market data and NWP on UTC hour
# Cast both to microsecond precision to ensure join key dtype consistency
df_market_2019 = df.with_columns(
    pl.col("timestamp").cast(pl.Datetime("us", "UTC")).dt.truncate("1h").alias("hour")
)
df_nwp_aligned = df_nwp_main.with_columns(
    pl.col("time").cast(pl.Datetime("us", "UTC")).dt.truncate("1h").alias("hour")
)

# Inner join on hour
df_joined = df_market_2019.join(df_nwp_aligned, on="hour", how="inner")
n_joined = df_joined.shape[0]
EXPECTED_ROWS = 58872
TOLERANCE = 48

print(f"  Joined rows: {n_joined:,}")
print(f"  Expected: {EXPECTED_ROWS:,} ± {TOLERANCE}")

if abs(n_joined - EXPECTED_ROWS) > TOLERANCE:
    print(f"  WARNING: Row count {n_joined} differs from expected {EXPECTED_ROWS} by {abs(n_joined - EXPECTED_ROWS)} > {TOLERANCE}")
else:
    print(f"  OK: Row count within tolerance")

# NaN fraction per NWP column
nwp_cols = [c for c in NWP_VARIABLES.split(",")]
alignment_rows = []
for col in nwp_cols:
    if col not in df_joined.columns:
        print(f"  WARNING: NWP column '{col}' not found in joined df")
        continue
    n_nan = df_joined[col].is_null().sum()
    nan_frac = n_nan / n_joined if n_joined > 0 else float("nan")
    min_val = df_joined[col].drop_nulls().min() if n_joined > 0 else None
    max_val = df_joined[col].drop_nulls().max() if n_joined > 0 else None
    mean_val = df_joined[col].drop_nulls().mean() if n_joined > 0 else None
    status = "OK" if nan_frac < 0.02 else "FAIL"
    print(f"  {col}: nan_frac={nan_frac:.4f} [{status}], min={min_val:.2f}, max={max_val:.2f}, mean={mean_val:.2f}")
    if nan_frac >= 0.02:
        print(f"    ERROR: NaN fraction {nan_frac:.4f} >= 2% threshold")
    alignment_rows.append({
        "col": col,
        "n_nan": n_nan,
        "nan_frac": round(float(nan_frac), 6),
        "min_val": float(min_val) if min_val is not None else None,
        "max_val": float(max_val) if max_val is not None else None,
        "mean_val": float(mean_val) if mean_val is not None else None,
    })

pl.DataFrame(alignment_rows).write_csv(RESULTS_DIR / "nwp_alignment_summary.csv")
print(f"  Saved nwp_alignment_summary.csv ({len(alignment_rows)} rows)")

# ---------------------------------------------------------------------------
# Step 6: Additional diagnostic plots
# ---------------------------------------------------------------------------
print("\n=== Step 6: Diagnostic plots ===")

# Use the joined df for plots
# Find a 30-day window with good solar data (July 2021)
sample_start = pl.lit("2021-07-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
sample_end = pl.lit("2021-07-31").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")

df_sample = df_joined.filter(
    (pl.col("hour") >= sample_start) & (pl.col("hour") <= sample_end)
).sort("hour")


def has_col(df: pl.DataFrame, col: str) -> bool:
    return col in df.columns


# Plot 03: cloudcover vs gen_solar/cap_solar
print("  Plot 03: cloudcover vs gen_solar")
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

if has_col(df_sample, "cloudcover") and has_col(df_sample, "gen_solar") and has_col(df_sample, "cap_solar"):
    hours = df_sample["hour"].to_list()
    axes[0].plot(hours, df_sample["cloudcover"].to_list(), color="gray", linewidth=0.8, label="Cloud cover (%)")
    axes[0].set_ylabel("Cloud cover (%)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("30-day sample (July 2021): Cloud cover vs Solar generation")

    axes[1].plot(hours, df_sample["gen_solar"].to_list(), color="orange", linewidth=0.8, label="gen_solar (MW)")
    if has_col(df_sample, "cap_solar"):
        axes[1].plot(hours, df_sample["cap_solar"].to_list(), color="red", linestyle="--", linewidth=0.6, label="cap_solar (MW)")
    axes[1].set_ylabel("Generation (MW)")
    axes[1].set_xlabel("Hour (UTC)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    synth_note = " [SYNTHETIC NWP]" if fetch_was_synthetic.get("DE_LU centroid") else ""
    fig.suptitle(f"NWP Cloudcover vs Solar Generation{synth_note}", fontsize=12)
else:
    axes[0].text(0.5, 0.5, "Missing columns", ha="center", transform=axes[0].transAxes)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "03_nwp_cloudcover_timeseries_sample.png", dpi=120)
plt.close(fig)
print("  Saved: 03_nwp_cloudcover_timeseries_sample.png")

# Plot 04: wind_speed_100m vs gen_wind_onshore
print("  Plot 04: wind_speed_100m vs gen_wind_onshore")
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

if has_col(df_sample, "wind_speed_100m") and has_col(df_sample, "gen_wind_onshore"):
    hours = df_sample["hour"].to_list()
    axes[0].plot(hours, df_sample["wind_speed_100m"].to_list(), color="steelblue", linewidth=0.8, label="Wind speed 100m (m/s)")
    axes[0].set_ylabel("Wind speed 100m (m/s)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("30-day sample (July 2021): NWP Wind Speed vs Wind Generation")

    axes[1].plot(hours, df_sample["gen_wind_onshore"].to_list(), color="green", linewidth=0.8, label="gen_wind_onshore (MW)")
    axes[1].set_ylabel("Generation (MW)")
    axes[1].set_xlabel("Hour (UTC)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    synth_note = " [SYNTHETIC NWP]" if fetch_was_synthetic.get("DE_LU centroid") else ""
    fig.suptitle(f"NWP Wind Speed 100m vs Onshore Wind Generation{synth_note}", fontsize=12)
else:
    axes[0].text(0.5, 0.5, "Missing columns", ha="center", transform=axes[0].transAxes)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "04_nwp_wind_speed_100m_timeseries_sample.png", dpi=120)
plt.close(fig)
print("  Saved: 04_nwp_wind_speed_100m_timeseries_sample.png")

# Plot 05: radiation vs gen_solar for one summer week
print("  Plot 05: radiation vs gen_solar (summer week)")
week_start = pl.lit("2021-06-21").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
week_end = pl.lit("2021-06-28").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
df_week = df_joined.filter(
    (pl.col("hour") >= week_start) & (pl.col("hour") <= week_end)
).sort("hour")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

if has_col(df_week, "direct_radiation") and has_col(df_week, "diffuse_radiation") and has_col(df_week, "gen_solar"):
    hours = df_week["hour"].to_list()
    axes[0].plot(hours, df_week["direct_radiation"].to_list(), color="gold", linewidth=1.0, label="Direct radiation (W/m²)")
    axes[0].plot(hours, df_week["diffuse_radiation"].to_list(), color="orange", linewidth=1.0, linestyle="--", label="Diffuse radiation (W/m²)")
    axes[0].set_ylabel("Radiation (W/m²)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title("Summer week (June 21-28 2021): NWP Radiation vs Solar Generation")

    axes[1].plot(hours, df_week["gen_solar"].to_list(), color="orange", linewidth=1.0, label="gen_solar (MW)")
    axes[1].set_ylabel("Generation (MW)")
    axes[1].set_xlabel("Hour (UTC)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    synth_note = " [SYNTHETIC NWP]" if fetch_was_synthetic.get("DE_LU centroid") else ""
    fig.suptitle(f"NWP Radiation vs Solar Generation{synth_note}", fontsize=12)
else:
    axes[0].text(0.5, 0.5, "Missing columns", ha="center", transform=axes[0].transAxes)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "05_nwp_radiation_timeseries_sample.png", dpi=120)
plt.close(fig)
print("  Saved: 05_nwp_radiation_timeseries_sample.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n=== Summary ===")
for gen_col, res in audit_results.items():
    print(f"  {gen_col}: clip_frac={res['clip_frac']:.1%}, ratio_median={res['ratio_median']:.3f}")

print(f"\n  Joined rows: {n_joined:,} (expected {EXPECTED_ROWS:,} ± {TOLERANCE})")
print(f"  NWP data: {'SYNTHETIC' if fetch_was_synthetic.get('DE_LU centroid') else 'REAL'}")
print(f"\n  NWP parquet files:")
print(f"    {NWP_DE_LU}")
print(f"    {NWP_NORTH_SEA}")
print(f"\n  Results dir: {RESULTS_DIR}")
print(f"\n  Plots saved:")
for i in range(1, 6):
    prefix = f"0{i}_" if i < 10 else f"{i}_"
    candidates = list(RESULTS_DIR.glob(f"{prefix}*.png"))
    for p in candidates:
        print(f"    {p}")

print("\nDone.")
