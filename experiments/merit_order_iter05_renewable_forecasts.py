"""
Iter 5 — Forecast remaining renewables (wind onshore, wind offshore, hydro RoR, small_renewables).

Reuses RidgeForecaster from iter 4. For each target:
  - Compute utilisation rate (gen_X / cap_X), clipped [0,1], zero where cap=0
  - Apply target-specific feature builder (wind uses synoptic lags; hydro/small use weekly lags)
  - Evaluate via ForecastValidator (10-fold, 38h horizon, forecast_hour=10)
  - Compute WAPE per fold + mean/std
  - Compute bias-by-hour-of-day (mean residual per hour) for systematic error analysis

Outputs (experiments/results/merit_order_iter05_renewable_forecasts/{timestamp}/):
  results_summary.csv         — one row per target with mean_wape, std_wape, mean_bias
  results_per_fold.csv        — per-target per-fold WAPE
  bias_by_hour.csv            — per-target per-hour mean residual
  plot_wape_comparison.png    — bar chart: WAPE per target (mean ± std)
  plot_bias_by_hour_{target}.png — bias profile per target (4 plots)
  summary.txt                 — human-readable summary
"""

from __future__ import annotations

import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster
from energy_trading.evaluation.forecast_validator import ForecastValidator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
POST_2019_CUTOFF = datetime(2019, 1, 1, tzinfo=timezone.utc)
HORIZON = 38
FORECAST_HOUR = 10
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 19
MIN_TRAINING_SIZE = 168 * 4  # 4 weeks minimum

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter05_renewable_forecasts/{TIMESTAMP}"

# Small renewables: aggregate these into one target
SMALL_RENEWABLE_GEN_COLS = ["gen_biomass", "gen_waste", "gen_other_renewable", "gen_geothermal"]
SMALL_RENEWABLE_CAP_COLS = ["cap_biomass", "cap_waste", "cap_other_renewable", "cap_geothermal"]


# ---------------------------------------------------------------------------
# Feature builders (target-specific)
# ---------------------------------------------------------------------------

def _wind_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Feature builder for wind (onshore + offshore).

    Uses synoptic-scale lags (48h, 72h, 168h) and rolling-72h mean.
    Wind intraday cycle is weak; cyclic-hour still included as a control.
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365).cos().alias("doy_cos"),
        y.shift(48).alias("lag_48"),
        y.shift(72).alias("lag_72"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=72).alias("rolling_72h_mean"),
    )


def _hydro_ror_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Feature builder for hydro run-of-river.

    Hydro is less synoptic (river flow has longer timescale), more weekly/seasonal.
    Use lag-24h + lag-168h + rolling-7d mean. Cyclic hour and doy for seasonality.
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
    )


def _small_renewables_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Feature builder for small_renewables aggregate (biomass+waste+other+geothermal).

    These sources are largely dispatchable or near-constant. No strong cyclic patterns.
    Use lag-24h, lag-168h, rolling-7d mean as primary signals.
    Cyclic hour/doy for completeness (biomass/waste have some weekend/seasonal pattern).
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
    )


# ---------------------------------------------------------------------------
# Data loading and preparation
# ---------------------------------------------------------------------------

def load_full_df(parquet_path: Path) -> pl.DataFrame:
    """Load market data and filter post-2019."""
    df = pl.read_parquet(parquet_path)
    df = df.filter(pl.col("timestamp") >= POST_2019_CUTOFF)
    df = df.rename({"timestamp": "ds"})
    df = df.sort("ds")
    return df


def compute_utilisation(gen_col: pl.Series, cap_col: pl.Series) -> pl.Series:
    """Compute gen/cap, handling div-by-zero (zero where cap=0), clipped [0,1]."""
    util = pl.when(cap_col == 0.0).then(0.0).otherwise(gen_col / cap_col)
    return util.clip(0.0, 1.0)


def prepare_target_df(df: pl.DataFrame, target_name: str, gen_cols: list[str], cap_cols: list[str]) -> pl.DataFrame:
    """Aggregate gen and cap, compute utilisation rate, return (ds, target_name)."""
    # Aggregate generation and capacity (sum across plants for aggregates)
    total_gen = pl.sum_horizontal(*[pl.col(c) for c in gen_cols])
    total_cap = pl.sum_horizontal(*[pl.col(c) for c in cap_cols])

    df_t = df.with_columns(
        total_gen.alias("_gen_total"),
        total_cap.alias("_cap_total"),
    )

    # Compute utilisation with zero-cap handling
    df_t = df_t.with_columns(
        pl.when(pl.col("_cap_total") == 0.0)
        .then(0.0)
        .otherwise(pl.col("_gen_total") / pl.col("_cap_total"))
        .clip(0.0, 1.0)
        .alias(target_name)
    )

    return df_t.select(["ds", target_name])


# ---------------------------------------------------------------------------
# Bias-by-hour computation
# ---------------------------------------------------------------------------

def compute_bias_by_hour(
    actuals: pl.DataFrame,
    forecasts: pl.DataFrame,
    target_name: str,
) -> pl.DataFrame:
    """Compute mean residual (forecast - actual) per hour of day."""
    # actuals and forecasts share the same 'ds' column (aligned rows)
    residuals = forecasts.with_columns(
        (pl.col(target_name) - actuals[target_name]).alias("residual"),
        actuals["ds"].dt.hour().alias("hour"),
    )
    bias_by_hour = (
        residuals
        .group_by("hour")
        .agg(
            pl.col("residual").mean().alias("mean_residual"),
            pl.col("residual").std().alias("std_residual"),
            pl.col("residual").count().alias("n"),
        )
        .sort("hour")
    )
    return bias_by_hour


# ---------------------------------------------------------------------------
# Single-target evaluation
# ---------------------------------------------------------------------------

def evaluate_target(
    target_name: str,
    target_df: pl.DataFrame,
    feature_builder: callable,
    label: str,
) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    """Fit and evaluate a RidgeForecaster for one target.

    Returns:
        summary_dict: {target, mean_wape, std_wape, mean_bias, per_fold_wapes}
        per_fold_df:  pl.DataFrame with fold-level metrics
        bias_by_hour: pl.DataFrame with hour-level mean residuals
    """
    print(f"\n{'='*60}")
    print(f"Target: {target_name} ({label})")
    print(f"  Rows: {len(target_df):,}  |  range: {target_df['ds'][0]}..{target_df['ds'][-1]}")
    util_vals = target_df[target_name]
    print(f"  Utilisation: min={util_vals.min():.4f}  max={util_vals.max():.4f}  mean={util_vals.mean():.4f}")

    forecaster = RidgeForecaster(
        quantity_name=target_name,
        max_horizon=HORIZON,
        freq="1h",
        feature_builder=feature_builder,
        model_name_override=f"RidgeCV[{target_name}]",
    )

    validator = ForecastValidator(
        forecast_hour=FORECAST_HOUR,
        forecast_horizon=HORIZON,
        n_test_periods=N_FOLDS,
        test_frequency_days=TEST_FREQUENCY_DAYS,
        min_training_size=MIN_TRAINING_SIZE,
    )

    results = validator.validate(forecaster, target_df, quantity_name=target_name)
    validator.print_summary(results)

    stats = results.summary_stats()
    mean_wape = stats["mean_wape"]
    std_wape = stats["std_wape"]
    mean_bias = stats["mean_bias"]

    # Per-fold rows
    fold_rows = []
    for i, m in enumerate(results.metrics):
        fold_rows.append({
            "target": target_name,
            "fold": i + 1,
            "test_timestamp": str(m.test_timestamp),
            "wape": round(m.wape, 4),
            "bias": round(m.bias, 6),
            "mae": round(m.mae, 6),
            "rmse": round(m.rmse, 6),
        })
    per_fold_df = pl.DataFrame(fold_rows)

    # Bias by hour
    bias_by_hour = compute_bias_by_hour(results.actuals, results.forecasts, target_name)
    bias_by_hour = bias_by_hour.with_columns(pl.lit(target_name).alias("target"))

    wapes = [m.wape for m in results.metrics]
    summary_dict = {
        "target": target_name,
        "label": label,
        "mean_wape": round(mean_wape, 4),
        "std_wape": round(std_wape, 4),
        "mean_bias": round(mean_bias, 6),
        "per_fold_wapes": wapes,
    }

    print(f"\n  >>> WAPE: {mean_wape:.2f}% +/- {std_wape:.2f}%  bias={mean_bias:+.4f}")
    return summary_dict, per_fold_df, bias_by_hour


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_wape_comparison(summaries: list[dict], out_dir: Path) -> None:
    """Bar chart comparing WAPE across all targets."""
    targets = [s["label"] for s in summaries]
    means = [s["mean_wape"] for s in summaries]
    stds = [s["std_wape"] for s in summaries]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(targets))
    bars = ax.bar(x, means, yerr=stds, color="steelblue", edgecolor="black",
                  capsize=5, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=15, ha="right")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Renewable Utilisation-Rate Forecast WAPE (iter 5)\n10-fold walk-forward, 38h horizon")
    ax.grid(axis="y", alpha=0.3)
    # Annotate bars
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{mean:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "plot_wape_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_dir / 'plot_wape_comparison.png'}")


def plot_bias_by_hour(bias_df: pl.DataFrame, target_name: str, label: str, out_dir: Path) -> None:
    """Line plot of mean residual per hour-of-day for one target."""
    hours = bias_df["hour"].to_numpy()
    mean_res = bias_df["mean_residual"].to_numpy()
    std_res = bias_df["std_residual"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hours, mean_res, color="steelblue", linewidth=2, marker="o", markersize=4, label="mean residual")
    ax.fill_between(hours, mean_res - std_res, mean_res + std_res, alpha=0.15, color="steelblue", label="±1 std")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Forecast − Actual (utilisation rate)")
    ax.set_title(f"Bias by Hour-of-Day: {label} (iter 5)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fname = out_dir / f"plot_bias_by_hour_{target_name}.png"
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutputs -> {OUT_DIR}\n")

    # -- Load data -----------------------------------------------------------
    print("Loading market data (post-2019)...")
    df = load_full_df(PARQUET_PATH)
    print(f"  Loaded {len(df):,} rows  |  {df['ds'][0]} .. {df['ds'][-1]}")

    # -- Define targets -------------------------------------------------------
    target_configs = [
        {
            "name": "utilisation_wind_onshore",
            "label": "Wind Onshore",
            "gen_cols": ["gen_wind_onshore"],
            "cap_cols": ["cap_wind_onshore"],
            "feature_builder": _wind_feature_builder,
        },
        {
            "name": "utilisation_wind_offshore",
            "label": "Wind Offshore",
            "gen_cols": ["gen_wind_offshore"],
            "cap_cols": ["cap_wind_offshore"],
            "feature_builder": _wind_feature_builder,
        },
        {
            "name": "utilisation_hydro_ror",
            "label": "Hydro RoR",
            "gen_cols": ["gen_hydro_run_of_river"],
            "cap_cols": ["cap_hydro_run_of_river"],
            "feature_builder": _hydro_ror_feature_builder,
        },
        {
            "name": "utilisation_small_renewables",
            "label": "Small Renewables",
            "gen_cols": SMALL_RENEWABLE_GEN_COLS,
            "cap_cols": SMALL_RENEWABLE_CAP_COLS,
            "feature_builder": _small_renewables_feature_builder,
        },
    ]

    # -- Evaluate each target -------------------------------------------------
    all_summaries = []
    all_fold_dfs = []
    all_bias_dfs = []

    for cfg in target_configs:
        target_df = prepare_target_df(
            df,
            target_name=cfg["name"],
            gen_cols=cfg["gen_cols"],
            cap_cols=cfg["cap_cols"],
        )

        summary, per_fold_df, bias_by_hour = evaluate_target(
            target_name=cfg["name"],
            target_df=target_df,
            feature_builder=cfg["feature_builder"],
            label=cfg["label"],
        )
        all_summaries.append(summary)
        all_fold_dfs.append(per_fold_df)
        all_bias_dfs.append(bias_by_hour)

    # -- Combine and save CSVs ------------------------------------------------
    # Summary: one row per target
    summary_rows = [
        {
            "target": s["target"],
            "label": s["label"],
            "mean_wape": s["mean_wape"],
            "std_wape": s["std_wape"],
            "mean_bias": s["mean_bias"],
        }
        for s in all_summaries
    ]
    summary_df = pl.DataFrame(summary_rows)
    summary_df.write_csv(OUT_DIR / "results_summary.csv")
    print(f"\nSaved: {OUT_DIR / 'results_summary.csv'}")

    # Per-fold: all targets stacked
    all_folds_combined = pl.concat(all_fold_dfs)
    all_folds_combined.write_csv(OUT_DIR / "results_per_fold.csv")
    print(f"Saved: {OUT_DIR / 'results_per_fold.csv'}")

    # Bias by hour: all targets stacked
    bias_combined = pl.concat(all_bias_dfs)
    bias_combined.write_csv(OUT_DIR / "bias_by_hour.csv")
    print(f"Saved: {OUT_DIR / 'bias_by_hour.csv'}")

    # -- Plots ----------------------------------------------------------------
    plot_wape_comparison(all_summaries, OUT_DIR)

    for s, bias_df_target in zip(all_summaries, all_bias_dfs):
        plot_bias_by_hour(bias_df_target, s["target"], s["label"], OUT_DIR)

    # -- Human-readable summary -----------------------------------------------
    lines = [
        "Iter 5 — Remaining Renewables Utilisation-Rate Forecast (RidgeForecaster)",
        "=" * 75,
        f"Data: DE_LU post-2019  |  Horizon: {HORIZON}h  |  Folds: {N_FOLDS}  |  Forecast hour: {FORECAST_HOUR}:00 UTC",
        f"Test frequency: every {TEST_FREQUENCY_DAYS} days",
        "",
        "WAPE SUMMARY",
        "-" * 40,
    ]
    for s in all_summaries:
        fold_wapes_str = ", ".join(f"{w:.1f}%" for w in s["per_fold_wapes"])
        lines.append(f"  {s['label']:<22} mean={s['mean_wape']:.2f}% ± {s['std_wape']:.2f}%  bias={s['mean_bias']:+.4f}")
        lines.append(f"    Per-fold: {fold_wapes_str}")
        lines.append("")

    lines += [
        "BIAS-BY-HOUR ANALYSIS",
        "-" * 40,
        "  See plot_bias_by_hour_{target}.png for each target.",
        "  Systematic positive bias → model over-forecasts that hour.",
        "  Systematic negative bias → model under-forecasts that hour.",
        "",
        "RESIDUAL NON-LINEARITY ASSESSMENT",
        "-" * 40,
        "  Targets with high WAPE or large hourly bias variability are",
        "  candidates for RF upgrade in iter 7.",
    ]
    summary_text = "\n".join(lines)
    (OUT_DIR / "summary.txt").write_text(summary_text)
    print(f"\nSaved: {OUT_DIR / 'summary.txt'}")

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    for s in all_summaries:
        print(f"  {s['label']:<22} WAPE = {s['mean_wape']:.2f}% ± {s['std_wape']:.2f}%")

    print(f"\nDone. All results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
