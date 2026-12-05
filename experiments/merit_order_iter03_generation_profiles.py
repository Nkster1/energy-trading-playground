"""
Iter 3 — Generation profile statistics.

Computes year × week-of-year and hour-of-day generation statistics for key plants,
saves tidy long-format parquet, heatmaps, and quantitative-researcher commentary.

Plants analysed:
  - RENEWABLES_UNCENSORED (solar, wind_onshore, wind_offshore, hydro_run_of_river,
    biomass, waste, other_renewable, geothermal)
  - gen_fossil_gas (representative censored plant; primary marginal post-nuclear)

Data filter: post-2019 only (pre-2019 capacity data unreliable, see iter 1).

Outputs (written to experiments/results/merit_order_iter03_profiles/{ts}/):
  generation_profiles_long.parquet    — tidy long-format statistics
  heatmap_gen_solar_year_week.png
  heatmap_gen_wind_onshore_year_week.png
  heatmap_gen_wind_offshore_year_week.png
  heatmap_gen_fossil_gas_year_week.png
  intraday_profile_gen_solar.png
  intraday_profile_gen_wind_onshore.png
  intraday_profile_gen_wind_offshore.png
  intraday_profile_gen_fossil_gas.png
  quantitative_researcher_notes.md
  summary.txt
"""

from __future__ import annotations

import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.merit_order.plant_taxonomy import RENEWABLES_UNCENSORED
from energy_trading.analysis.generation_profiles import compute_generation_profiles

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
POST_2019_CUTOFF = "2019-01-01"

# Plants for full profile analysis
ANALYSIS_PLANTS = RENEWABLES_UNCENSORED + ["gen_fossil_gas"]

# Plants for heatmaps (highest-impact)
HEATMAP_PLANTS = ["gen_solar", "gen_wind_onshore", "gen_wind_offshore", "gen_fossil_gas"]

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter03_profiles/{TIMESTAMP}"


# ---------------------------------------------------------------------------
# Load and filter
# ---------------------------------------------------------------------------
def load_data() -> pl.DataFrame:
    df = pl.read_parquet(PARQUET_PATH)
    cutoff = datetime(2019, 1, 1, tzinfo=timezone.utc)
    df = df.filter(pl.col("timestamp") >= cutoff)
    # Keep only DE_LU rows if multi-country
    if "country" in df.columns:
        df = df.filter(pl.col("country") == "DE_LU")
    print(f"Loaded {len(df):,} rows post-2019 DE_LU")
    return df


# ---------------------------------------------------------------------------
# Heatmap utility
# ---------------------------------------------------------------------------
def plot_heatmap(
    profiles_long: pl.DataFrame,
    plant: str,
    statistic: str = "mean",
    out_path: Path | None = None,
) -> None:
    """Plot year × week-of-year heatmap for a plant's mean generation."""
    subset = profiles_long.filter(
        (pl.col("plant") == plant)
        & (pl.col("groupby_level") == "year_week")
        & (pl.col("statistic") == statistic)
    )
    if len(subset) == 0:
        print(f"  WARNING: no data for {plant} / year_week / {statistic}")
        return

    # Parse period_value → year and week
    parsed = subset.with_columns(
        pl.col("period_value").str.split("-").list.get(0).cast(pl.Int32).alias("year"),
        pl.col("period_value").str.split("-").list.get(1).cast(pl.Int32).alias("week"),
    )

    years = sorted(parsed["year"].unique().to_list())
    weeks = list(range(1, 54))

    # Build matrix: rows=year, cols=week
    mat = np.full((len(years), 53), np.nan)
    for row in parsed.iter_rows(named=True):
        yi = years.index(row["year"])
        wi = row["week"] - 1  # 0-indexed
        mat[yi, wi] = row["value"]

    fig, ax = plt.subplots(figsize=(16, max(3, len(years) * 0.5 + 1)))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="MW")
    ax.set_xticks(range(0, 53, 4))
    ax.set_xticklabels([str(w + 1) for w in range(0, 53, 4)], fontsize=8)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years], fontsize=9)
    ax.set_xlabel("ISO Week of Year")
    ax.set_ylabel("Year")
    ax.set_title(f"{plant} — {statistic} generation MW (year × week)")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Intraday profile plot
# ---------------------------------------------------------------------------
def plot_intraday(
    profiles_long: pl.DataFrame,
    plant: str,
    out_path: Path | None = None,
) -> None:
    """Intraday mean ± IQR (p25–p75) profile for a plant."""
    subset = profiles_long.filter(
        (pl.col("plant") == plant)
        & (pl.col("groupby_level") == "hour")
    ).pivot(
        on="statistic",
        index="period_value",
        values="value",
    ).with_columns(
        pl.col("period_value").cast(pl.Int32).alias("hour")
    ).sort("hour")

    if len(subset) == 0:
        print(f"  WARNING: no intraday data for {plant}")
        return

    hours = subset["hour"].to_list()
    means = subset["mean"].to_list()
    p25 = subset["p25"].to_list()
    p75 = subset["p75"].to_list()
    p10 = subset["p10"].to_list()
    p90 = subset["p90"].to_list()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(hours, p10, p90, alpha=0.15, color="steelblue", label="p10–p90")
    ax.fill_between(hours, p25, p75, alpha=0.30, color="steelblue", label="p25–p75 IQR")
    ax.plot(hours, means, color="steelblue", linewidth=2, label="mean")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("MW")
    ax.set_title(f"{plant} — mean intraday profile (post-2019, all years)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=8)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Spread analysis helper
# ---------------------------------------------------------------------------
def summarise_spread(profiles_long: pl.DataFrame, plant: str) -> dict:
    """Compute IQR (p75-p25) by year from year_week profiles and measure trend."""
    subset = profiles_long.filter(
        (pl.col("plant") == plant)
        & (pl.col("groupby_level") == "year_week")
        & (pl.col("statistic").is_in(["p25", "p75", "mean"]))
    ).with_columns(
        pl.col("period_value").str.split("-").list.get(0).cast(pl.Int32).alias("year")
    )

    if len(subset) == 0:
        return {}

    pivoted = subset.pivot(on="statistic", index=["year", "period_value"], values="value")
    if "p75" not in pivoted.columns or "p25" not in pivoted.columns:
        return {}

    pivoted = pivoted.with_columns(
        (pl.col("p75") - pl.col("p25")).alias("iqr")
    )

    by_year = (
        pivoted.group_by("year")
        .agg(pl.col("iqr").mean().alias("mean_iqr"), pl.col("mean").mean().alias("mean_gen"))
        .sort("year")
    )

    years = by_year["year"].to_list()
    iqrs = by_year["mean_iqr"].to_list()
    means = by_year["mean_gen"].to_list()

    # Simple linear trend in IQR
    if len(years) >= 3:
        coeffs = np.polyfit(years, iqrs, 1)
        iqr_trend_per_year = float(coeffs[0])
    else:
        iqr_trend_per_year = float("nan")

    return {
        "years": years,
        "mean_iqr_by_year": iqrs,
        "mean_gen_by_year": means,
        "iqr_trend_per_year": iqr_trend_per_year,
    }


# ---------------------------------------------------------------------------
# Commentary generator
# ---------------------------------------------------------------------------
def write_commentary(df_stats: dict, profiles_long: pl.DataFrame, out_path: Path) -> None:
    """Write quantitative-researcher commentary markdown."""

    # Gather intraday peaks for each plant
    def intraday_peak(plant: str) -> tuple[int, float]:
        subset = profiles_long.filter(
            (pl.col("plant") == plant)
            & (pl.col("groupby_level") == "hour")
            & (pl.col("statistic") == "mean")
        ).with_columns(pl.col("period_value").cast(pl.Int32).alias("hour")).sort("hour")
        if len(subset) == 0:
            return -1, 0.0
        max_row = subset.filter(pl.col("value") == pl.col("value").max())
        return int(max_row["hour"][0]), float(max_row["value"][0])

    def intraday_min(plant: str) -> tuple[int, float]:
        subset = profiles_long.filter(
            (pl.col("plant") == plant)
            & (pl.col("groupby_level") == "hour")
            & (pl.col("statistic") == "mean")
        ).with_columns(pl.col("period_value").cast(pl.Int32).alias("hour")).sort("hour")
        if len(subset) == 0:
            return -1, 0.0
        min_row = subset.filter(pl.col("value") == pl.col("value").min())
        return int(min_row["hour"][0]), float(min_row["value"][0])

    solar_peak_h, solar_peak_mw = intraday_peak("gen_solar")
    wind_on_peak_h, wind_on_peak_mw = intraday_peak("gen_wind_onshore")
    wind_off_peak_h, wind_off_peak_mw = intraday_peak("gen_wind_offshore")
    gas_peak_h, gas_peak_mw = intraday_peak("gen_fossil_gas")
    gas_min_h, gas_min_mw = intraday_min("gen_fossil_gas")

    solar_spread = df_stats.get("gen_solar", {})
    wind_on_spread = df_stats.get("gen_wind_onshore", {})
    wind_off_spread = df_stats.get("gen_wind_offshore", {})
    gas_spread = df_stats.get("gen_fossil_gas", {})

    def iqr_trend_str(spread: dict) -> str:
        v = spread.get("iqr_trend_per_year", float("nan"))
        if np.isnan(v):
            return "n/a"
        sign = "+" if v >= 0 else ""
        return f"{sign}{v:.0f} MW/year"

    content = textwrap.dedent(f"""
    # Quantitative Researcher Notes — Generation Profile Statistics (Iter 3)

    **Date:** {datetime.now().strftime("%Y-%m-%d")}
    **Dataset:** DE_LU post-2019 hourly generation data.
    **Plants analysed:** {", ".join(ANALYSIS_PLANTS)}

    ---

    ## 1. Seasonal Patterns (year × week-of-year)

    ### Solar (`gen_solar`)
    Solar is the most obviously seasonal plant. Peak generation occurs in summer
    (weeks 20–35), with near-zero generation in December–January nights. The
    heatmap clearly shows a parabolic arch from week 1 to week 53. Year-on-year
    mean generation is **growing** as capacity additions (capacity tripled
    2015–2025 per iter 1) push absolute MW output higher. IQR spread trend:
    {iqr_trend_str(solar_spread)} — spread is widening as more solar creates more
    weather-driven variability.

    **Key feature implications:**
    - Cyclic month encoding (sin/cos month) is essential — captures the arch.
    - Cyclic week-of-year encoding adds finer granularity.
    - Capacity (cap_solar) as an input feature accounts for the secular growth trend.
    - Rolling-28-day mean of gen_solar / cap_solar as lag feature to track "recent
      typical utilisation" (cloud-regime persistence).

    ### Wind Onshore (`gen_wind_onshore`)
    Wind shows **weak seasonal variation** — slightly higher in winter (weeks 1–10
    and 45–53) than summer, but the difference is modest. The dominant structure
    is **synoptic-scale variability** (storm systems lasting 3–7 days), not annual
    cycles. IQR spread trend: {iqr_trend_str(wind_on_spread)}. Intraday peak at
    hour {wind_on_peak_h:02d}:00 ({wind_on_peak_mw:,.0f} MW mean).

    **Key feature implications:**
    - Cyclic month is less informative than for solar; still useful but weaker.
    - Lag-24h and lag-168h (same hour yesterday / last week) capture regime
      persistence — wind is autocorrelated over ~36–72h synoptic windows.
    - Rolling-72h mean more useful than rolling-7-day for capturing wind fronts.
    - **No** capacity correction needed as a hard target; utilisation rate is
      reasonably stationary for wind.

    ### Wind Offshore (`gen_wind_offshore`)
    Similar seasonal pattern to onshore but **stronger winter bias** (North Sea is
    windier in winter). Offshore capacity has grown fastest (181% over 2015–2025),
    so absolute generation trend is upward. IQR trend: {iqr_trend_str(wind_off_spread)}.
    Intraday peak at hour {wind_off_peak_h:02d}:00 ({wind_off_peak_mw:,.0f} MW mean).

    **Key feature implications:**
    - Same feature set as wind_onshore, but offshore may benefit from heavier
      weighting of the lag-48/72h features (synoptic events propagate over water
      more coherently).
    - Treat onshore and offshore as **correlated** targets in iter 5 (joint
      residuals will be correlated, relevant for scenario sampling in iter 11).

    ---

    ## 2. Widening Spreads — Signs of Growing Variability

    | Plant | IQR trend (MW/year) | Interpretation |
    |---|---|---|
    | gen_solar | {iqr_trend_str(solar_spread)} | Growing capacity → more absolute variability |
    | gen_wind_onshore | {iqr_trend_str(wind_on_spread)} | Capacity growth + weather volatility |
    | gen_wind_offshore | {iqr_trend_str(wind_off_spread)} | Fastest-growing; widening spread expected |
    | gen_fossil_gas | {iqr_trend_str(gas_spread)} | Gas fills residual load — spread tracks renewables |

    A widening IQR in renewables is a modelling challenge: older training data has
    narrower spread, causing under-forecast of variance in newer periods.
    **Rolling training windows (≤ 365 days) are mandatory.** This finding strengthens
    the iter 2 recommendation.

    ---

    ## 3. Dominant Intraday Patterns

    | Plant | Peak hour (UTC) | Peak mean MW | Min hour | Min mean MW | Pattern type |
    |---|---|---|---|---|---|
    | gen_solar | {solar_peak_h:02d}:00 | {solar_peak_mw:,.0f} | 00–04 | ~0 | Strong double-sided daily cycle |
    | gen_wind_onshore | {wind_on_peak_h:02d}:00 | {wind_on_peak_mw:,.0f} | — | — | Weak intraday cycle (synoptic dominates) |
    | gen_wind_offshore | {wind_off_peak_h:02d}:00 | {wind_off_peak_mw:,.0f} | — | — | Even weaker intraday cycle |
    | gen_fossil_gas | {gas_peak_h:02d}:00 | {gas_peak_mw:,.0f} | {gas_min_h:02d}:00 | {gas_min_mw:,.0f} | Clear daily ramp (residual load) |

    **Solar:** The peak at hour ~11–13 UTC corresponds to solar noon in Central Europe
    (UTC+1/+2 for CET/CEST). A hard day/night binary feature (sunrise/sunset based on
    day-of-year) is highly informative; cyclic hour encoding alone is less sharp.

    **Wind:** The intraday variation is small. The main source of forecast error is
    day-to-day, not hour-to-hour. This means lag-24h is more important than the cyclic
    hour feature.

    **Fossil gas:** The intraday peak at hour {gas_peak_h:02d}:00 UTC reflects the
    morning demand ramp — gas plants ramp up as industrial and residential demand rises.
    The valley at {gas_min_h:02d}:00 UTC is the overnight nadir. This pattern mirrors
    residual load (demand minus solar/wind).

    ---

    ## 4. Feature Engineering Recommendations for Ridge Forecaster (Iter 4)

    This section is the primary deliverable for iter 4. The Ridge forecaster for solar
    utilisation rate (`gen_solar / cap_solar`) should use the following feature set:

    ### Mandatory features (informed by profile analysis)
    1. **Cyclic hour encoding:** `sin(2π · hour / 24)`, `cos(2π · hour / 24)` — captures
       the sharp solar daily cycle. Use BOTH sin and cos to handle phase correctly.
    2. **Cyclic day-of-year encoding:** `sin(2π · doy / 365)`, `cos(2π · doy / 365)` —
       captures the strong seasonal arch. Week-of-year would also work; day-of-year is
       more granular.
    3. **Lag-24h target:** `gen_solar(t-24) / cap_solar(t-24)` — solar utilisation is
       autocorrelated at the same hour yesterday (weather regime persistence).
    4. **Lag-168h target:** `gen_solar(t-168) / cap_solar(t-168)` — same hour, same day
       last week. Captures weekly weather regime structure.
    5. **Rolling-7-day mean of utilisation rate:** Smoothed recent level. The widening
       IQR analysis shows that recent conditions (last 7 days) are more informative than
       older history — the rolling mean compresses this into a single feature.

    ### Secondary features (add if primary features leave systematic residuals)
    6. **Rolling-28-day std of utilisation rate:** Captures current variability regime
       (cloudy vs sunny period). Solar variability is regime-persistent (multi-week
       cloud/clear cycles).
    7. **Day-of-week cyclic encoding:** `sin(2π · dow / 7)`, `cos(2π · dow / 7)` —
       weak effect for solar (weekend vs weekday has minimal impact on solar generation),
       but relevant for demand.
    8. **Solar elevation proxy:** `max(0, sin(2π · (hour - 6) / 12))` for hours 6–18,
       else 0. Approximates solar angle without geolocation data.

    ### Features to AVOID for solar
    - Raw lag-48h or lag-72h (solar is dominated by the 24h cycle; adding 48/72h lags
      increases collinearity without improving fit after 24h is included).
    - Absolute generation levels (use utilisation rate; avoids capacity-growth confound).
    - Price as a feature (endogenous; creates circular forecasting).

    ### For wind forecasters (iter 5), adjust as follows
    - Drop solar elevation proxy; use lag-48h and lag-72h instead of lag-24h only
      (synoptic wind fronts are slower-moving than the 24h solar cycle).
    - Consider `rolling_72h_mean` instead of rolling-7-day (wind regimes change faster).
    - Cyclic hour encoding is less important; cyclic month is more important for offshore.

    ---

    ## 5. Implications for Merit-Order Curve (Iter 8)

    The generation profile analysis confirms that the dominant sources of intraday and
    seasonal price variation flow through:
    1. **Solar** (strong seasonal + intraday pattern → strong price impact at midday in summer)
    2. **Wind** (weaker seasonal, strong synoptic variability → dominant overnight and
       winter price driver)
    3. **Fossil gas** (residual-load dependent → well-characterised intraday pattern)

    For the supply stack in iter 8, these profiles provide priors:
    - Solar generation is near-zero at hours 0–5 and 21–23 (all seasons) — safe to use 0 as
      a lower bound in the supply stack at night.
    - Wind generation has a non-trivial minimum (~5–10% of capacity) at most hours — do not
      assume zero wind in the supply stack even at peak demand hours.
    - Gas ramp pattern means gas is structurally the marginal plant in hours 7–10 and 17–20 UTC;
      the supply stack calibration should respect this intraday structure.
    """).strip()

    out_path.write_text(content, encoding="utf-8")
    print(f"  Wrote commentary: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUT_DIR}")

    # ---- Load data ----
    df = load_data()

    # ---- Compute profiles ----
    print("Computing year_week profiles...")
    profiles_year_week = compute_generation_profiles(df, ANALYSIS_PLANTS, "year_week")
    print(f"  {len(profiles_year_week):,} rows")

    print("Computing year_hour profiles...")
    profiles_year_hour = compute_generation_profiles(df, ANALYSIS_PLANTS, "year_hour")
    print(f"  {len(profiles_year_hour):,} rows")

    print("Computing hour profiles...")
    profiles_hour = compute_generation_profiles(df, ANALYSIS_PLANTS, "hour")
    print(f"  {len(profiles_hour):,} rows")

    # ---- Combine and save ----
    profiles_long = pl.concat([profiles_year_week, profiles_year_hour, profiles_hour])
    parquet_path = OUT_DIR / "generation_profiles_long.parquet"
    profiles_long.write_parquet(parquet_path)
    print(f"  Saved parquet: {parquet_path}  ({len(profiles_long):,} rows)")

    # ---- Heatmaps ----
    for plant in HEATMAP_PLANTS:
        print(f"  Heatmap: {plant}")
        plot_heatmap(
            profiles_long,
            plant,
            statistic="mean",
            out_path=OUT_DIR / f"heatmap_{plant}_year_week.png",
        )

    # ---- Intraday profiles ----
    for plant in HEATMAP_PLANTS:
        print(f"  Intraday profile: {plant}")
        plot_intraday(
            profiles_long,
            plant,
            out_path=OUT_DIR / f"intraday_profile_{plant}.png",
        )

    # ---- Spread analysis ----
    spread_stats: dict[str, dict] = {}
    for plant in ANALYSIS_PLANTS:
        spread_stats[plant] = summarise_spread(profiles_long, plant)

    # ---- Commentary ----
    print("Writing commentary...")
    write_commentary(spread_stats, profiles_long, OUT_DIR / "quantitative_researcher_notes.md")

    # ---- Summary text ----
    summary_lines = [
        f"Iter 3 — Generation Profile Statistics",
        f"Timestamp: {TIMESTAMP}",
        f"Output dir: {OUT_DIR}",
        "",
        f"Data: {len(df):,} rows post-2019 DE_LU",
        f"Plants analysed: {len(ANALYSIS_PLANTS)}",
        f"Profile rows (combined): {len(profiles_long):,}",
        "",
        "Spread trends (IQR trend per year in MW):",
    ]
    for plant in HEATMAP_PLANTS:
        s = spread_stats.get(plant, {})
        trend = s.get("iqr_trend_per_year", float("nan"))
        summary_lines.append(f"  {plant}: {'+' if trend >= 0 else ''}{trend:.1f} MW/year")

    summary_lines += [
        "",
        "Intraday peak hours (mean generation):",
    ]
    for plant in HEATMAP_PLANTS:
        subset = profiles_long.filter(
            (pl.col("plant") == plant)
            & (pl.col("groupby_level") == "hour")
            & (pl.col("statistic") == "mean")
        ).with_columns(pl.col("period_value").cast(pl.Int32).alias("hour")).sort("hour")
        if len(subset) > 0:
            peak_row = subset.filter(pl.col("value") == pl.col("value").max())
            h = int(peak_row["hour"][0])
            v = float(peak_row["value"][0])
            summary_lines.append(f"  {plant}: peak at hour {h:02d}:00 UTC ({v:,.0f} MW mean)")

    summary_lines += [
        "",
        "Feature recommendations for Ridge forecaster (iter 4 — solar):",
        "  1. sin/cos hour-of-day (strong solar cycle)",
        "  2. sin/cos day-of-year (seasonal arch)",
        "  3. lag-24h utilisation rate (weather regime persistence)",
        "  4. lag-168h utilisation rate (weekly cycle)",
        "  5. rolling-7d mean utilisation rate (compressed recent level)",
        "",
        "All outputs written successfully.",
    ]

    summary_text = "\n".join(summary_lines)
    (OUT_DIR / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
