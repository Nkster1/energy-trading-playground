"""
Iter 10 - Cheap stochastic renewable forecast POC.

Complexity:
  - 3 targets x 10 folds x 38h x 3 quantiles x 20 scenarios.
  - No XGBoost, no retraining, no MIP.
  - Uses leave-one-fold-out residual bootstrap around saved iter-7 point forecasts.

Outputs:
  experiments/results/merit_order_iter10_stochastic_renewable_poc/{timestamp}/
"""

from __future__ import annotations

import sys
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.evaluation.metrics import bias, mae, rmse, wape

ITER07_DIR = Path(__file__).parent / "results/merit_order_iter07_rf_upgrade/20260509_143020"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter10_stochastic_renewable_poc/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"
N_SCENARIOS = 20
QUANTILES = [0.1, 0.5, 0.9]

TARGET_MODELS = {
    "solar_mw": "rf",
    "wind_onshore_mw": "ridge",
    "wind_offshore_mw": "rf",
}


def load_component_points() -> pl.DataFrame:
    validation_points = pl.read_parquet(ITER07_DIR / "validation_points.parquet")
    solar = pl.read_csv(ITER07_DIR / "solar_fold_tables/solar_rf_all_folds.csv", try_parse_dates=True).select(
        pl.lit("solar_mw").alias("target"),
        pl.lit("rf").alias("model"),
        pl.col("fold").cast(pl.Int64),
        pl.col("test_timestamp").cast(pl.Datetime("ns", "UTC")),
        pl.col("ds").cast(pl.Datetime("ns", "UTC")),
        pl.col("horizon").cast(pl.Int64),
        pl.col("actual_mw").alias("actual_mw"),
        pl.col("forecast_mw").alias("forecast_mw"),
        pl.col("cap_solar").alias("upper_bound_mw"),
    )
    wind_onshore = _wind_points(validation_points, "wind_onshore", "ridge", "wind_onshore_mw")
    wind_offshore = _wind_points(validation_points, "wind_offshore", "rf", "wind_offshore_mw")
    return pl.concat([solar, wind_onshore, wind_offshore]).with_columns(
        (pl.col("actual_mw") - pl.col("forecast_mw")).alias("residual_mw"),
        forecast_bucket_expr().alias("forecast_bucket"),
    )


def _wind_points(validation_points: pl.DataFrame, target: str, model: str, out_target: str) -> pl.DataFrame:
    return validation_points.filter((pl.col("target") == target) & (pl.col("model") == model)).select(
        pl.lit(out_target).alias("target"),
        pl.lit(model).alias("model"),
        pl.col("fold").cast(pl.Int64),
        pl.col("test_timestamp").cast(pl.Datetime("ns", "UTC")),
        pl.col("ds").cast(pl.Datetime("ns", "UTC")),
        pl.col("horizon").cast(pl.Int64),
        pl.col("actual").alias("actual_mw"),
        pl.col("forecast").alias("forecast_mw"),
        pl.lit(None, dtype=pl.Float64).alias("upper_bound_mw"),
    )


def forecast_bucket_expr() -> pl.Expr:
    return (
        pl.when(pl.col("forecast_mw") < 1_000)
        .then(pl.lit("zero"))
        .when(pl.col("forecast_mw") < 20_000)
        .then(pl.lit("low"))
        .when(pl.col("forecast_mw") < 50_000)
        .then(pl.lit("mid"))
        .otherwise(pl.lit("high"))
    )


def residual_pool(points: pl.DataFrame, target: str, fold: int, bucket: str) -> np.ndarray:
    pool = points.filter((pl.col("target") == target) & (pl.col("fold") != fold) & (pl.col("forecast_bucket") == bucket))
    if len(pool) < 30:
        pool = points.filter((pl.col("target") == target) & (pl.col("fold") != fold))
    return pool["residual_mw"].to_numpy()


def clip_forecast(values: np.ndarray, upper: float | None) -> np.ndarray:
    out = np.maximum(values, 0.0)
    if upper is not None and np.isfinite(upper):
        out = np.minimum(out, upper)
    return out


def build_quantiles_and_scenarios(points: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    quantile_rows: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(42)

    for row in points.iter_rows(named=True):
        pool = residual_pool(points, row["target"], int(row["fold"]), row["forecast_bucket"])
        residual_quantiles = np.quantile(pool, QUANTILES)
        upper = row["upper_bound_mw"]
        q_values = clip_forecast(float(row["forecast_mw"]) + residual_quantiles, upper)
        q10, q50, q90 = q_values.tolist()
        q50 = max(q50, q10)
        q90 = max(q90, q50)
        quantile_rows.append(
            {
                **{key: row[key] for key in ["target", "model", "fold", "test_timestamp", "ds", "horizon"]},
                "actual_mw": row["actual_mw"],
                "point_forecast_mw": row["forecast_mw"],
                "q10_mw": q10,
                "q50_mw": q50,
                "q90_mw": q90,
                "forecast_bucket": row["forecast_bucket"],
                "pool_n": len(pool),
            }
        )
        sampled = rng.choice(pool, size=N_SCENARIOS, replace=True)
        scenario_values = clip_forecast(float(row["forecast_mw"]) + sampled, upper)
        for scenario_id, value in enumerate(scenario_values, start=1):
            scenario_rows.append(
                {
                    "target": row["target"],
                    "model": row["model"],
                    "fold": int(row["fold"]),
                    "test_timestamp": row["test_timestamp"],
                    "ds": row["ds"],
                    "horizon": int(row["horizon"]),
                    "scenario_id": scenario_id,
                    "scenario_mw": float(value),
                }
            )

    return pl.DataFrame(quantile_rows), pl.DataFrame(scenario_rows)


def compute_metrics(qdf: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    interval_rows = []
    for target in sorted(qdf["target"].unique().to_list()):
        sub = qdf.filter(pl.col("target") == target)
        actual = sub["actual_mw"].to_numpy()
        for q, col in [(0.1, "q10_mw"), (0.5, "q50_mw"), (0.9, "q90_mw")]:
            pred = sub[col].to_numpy()
            rows.append(
                {
                    "target": target,
                    "quantile": q,
                    "coverage": float(np.mean(actual <= pred)),
                    "coverage_error": abs(float(np.mean(actual <= pred)) - q),
                    "wape": wape(actual, pred),
                    "bias": bias(actual, pred),
                    "mae": mae(actual, pred),
                    "rmse": rmse(actual, pred),
                }
            )
        interval_rows.append(
            {
                "target": target,
                "interval": "q10_q90",
                "coverage": float(np.mean((actual >= sub["q10_mw"].to_numpy()) & (actual <= sub["q90_mw"].to_numpy()))),
                "mean_width_mw": float(np.mean(sub["q90_mw"].to_numpy() - sub["q10_mw"].to_numpy())),
                "mean_actual_mw": float(np.mean(actual)),
            }
        )
    return pl.DataFrame(rows), pl.DataFrame(interval_rows)


def aggregate_total_scenarios(scenarios: pl.DataFrame) -> pl.DataFrame:
    return (
        scenarios.group_by(["fold", "test_timestamp", "ds", "horizon", "scenario_id"])
        .agg(pl.col("scenario_mw").sum().alias("total_renewable_scenario_mw"))
        .sort(["fold", "horizon", "scenario_id"])
    )


def save_fig(fig: plt.Figure, name: str, saved: list[str]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(path.relative_to(OUT_DIR)))


def make_plots(  # noqa: PLR0915
    qdf: pl.DataFrame,
    coverage: pl.DataFrame,
    intervals: pl.DataFrame,
    scenarios: pl.DataFrame,
) -> list[str]:
    saved: list[str] = []
    targets = sorted(qdf["target"].unique().to_list())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for target in targets:
        sub = coverage.filter(pl.col("target") == target).sort("quantile")
        axes[0].plot(sub["quantile"], sub["coverage"], marker="o", label=target)
    axes[0].plot([0.1, 0.9], [0.1, 0.9], color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Quantile coverage")
    axes[0].set_xlabel("Nominal quantile")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    width_pdf = intervals.to_pandas()
    axes[1].bar(width_pdf["target"], width_pdf["mean_width_mw"])
    axes[1].set_title("q10-q90 interval width")
    axes[1].set_ylabel("MW")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_quantile_coverage_and_width.png", saved)

    sample_fold = 10
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 8), sharex=True)
    for ax, target in zip(axes, targets, strict=True):
        sub = qdf.filter((pl.col("target") == target) & (pl.col("fold") == sample_fold)).sort("horizon")
        ax.fill_between(sub["horizon"], sub["q10_mw"], sub["q90_mw"], alpha=0.25, label="q10-q90")
        ax.plot(sub["horizon"], sub["actual_mw"], color="black", label="actual")
        ax.plot(sub["horizon"], sub["point_forecast_mw"], linestyle="--", label="point")
        ax.plot(sub["horizon"], sub["q50_mw"], linestyle=":", label="q50")
        ax.set_title(target)
        ax.set_ylabel("MW")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Horizon")
    fig.tight_layout()
    save_fig(fig, "plot_renewable_quantile_fans_fold10.png", saved)

    total = aggregate_total_scenarios(scenarios)
    sample = total.filter(pl.col("fold") == sample_fold)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for scenario_id in range(1, min(N_SCENARIOS, 10) + 1):
        path = sample.filter(pl.col("scenario_id") == scenario_id).sort("horizon")
        ax.plot(path["horizon"], path["total_renewable_scenario_mw"], alpha=0.35, linewidth=1)
    ax.set_title("Total renewable scenario traces - fold 10")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("MW")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_total_renewable_scenario_traces_fold10.png", saved)

    fig, axes = plt.subplots(1, len(targets), figsize=(14, 4), sharey=False)
    for ax, target in zip(axes, targets, strict=True):
        sub = qdf.filter(pl.col("target") == target)
        residual = sub["actual_mw"].to_numpy() - sub["point_forecast_mw"].to_numpy()
        ax.hist(residual, bins=35, alpha=0.8)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(target)
        ax.set_xlabel("actual - point MW")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_residual_distributions.png", saved)

    return saved


def write_summary(coverage: pl.DataFrame, intervals: pl.DataFrame, saved_plots: list[str]) -> None:
    summary = f"""
    Iter 10 - Stochastic renewable forecast POC

    Complexity:
    - 3 targets x 10 folds x 38h x 3 quantiles x {N_SCENARIOS} scenarios.
    - No XGBoost, no retraining, no MIP.
    - Leave-one-fold-out residual bootstrap around saved iter-7 point forecasts.

    Chosen branch:
    - Residual bootstrap by target and forecast-size bucket.
    - Rejected full XGBoost quantile sweep: too expensive for first stochastic POC.
    - Rejected MIP here: scenario calibration must be visible first.

    Coverage:
    {coverage}

    Intervals:
    {intervals}

    Interpretation:
    - This creates renewable supply distributions, not final price scenarios.
    - Iter 11 must add demand uncertainty and joint dependence/spike-state scenario synthesis.
    - Upside price spikes still require scarcity-conditioned price tails.

    Plots saved:
    {chr(10).join(f"- {plot}" for plot in saved_plots)}
    """
    (OUT_DIR / "summary.txt").write_text(textwrap.dedent(summary).strip() + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    points = load_component_points()
    qdf, scenarios = build_quantiles_and_scenarios(points)
    coverage, intervals = compute_metrics(qdf)
    total_scenarios = aggregate_total_scenarios(scenarios)
    saved_plots = make_plots(qdf, coverage, intervals, scenarios)

    points.write_parquet(OUT_DIR / "renewable_point_forecasts.parquet")
    qdf.write_parquet(OUT_DIR / "renewable_quantile_forecasts.parquet")
    scenarios.write_parquet(OUT_DIR / "renewable_component_scenarios.parquet")
    total_scenarios.write_parquet(OUT_DIR / "total_renewable_scenarios.parquet")
    coverage.write_csv(OUT_DIR / "coverage_by_target_quantile.csv")
    intervals.write_csv(OUT_DIR / "interval_metrics.csv")
    write_summary(coverage, intervals, saved_plots)

    print(f"Results written to {OUT_DIR}")
    print(coverage)


if __name__ == "__main__":
    main()
