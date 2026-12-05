"""
Iter 7 - Random forest upgrade/control comparison for merit-order inputs.

Canonical protocol:
  - post-2019 DE_LU data
  - ForecastValidator, 10 folds, 38h horizon, forecast_hour=10
  - compare RidgeForecaster vs RandomForestForecaster

Targets:
  - solar: gen_solar / cap_solar utilisation rate, plus MW conversion using cap_solar
  - wind_onshore: absolute MW
  - wind_offshore: absolute MW
  - demand: demand_relative = demand / rolling_7d_mean(demand)

Outputs are written to:
  experiments/results/merit_order_iter07_rf_upgrade/{timestamp}/
"""

from __future__ import annotations

import os
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.evaluation.forecast_validator import ForecastValidator, ValidationResults
from energy_trading.evaluation.metrics import bias, mae, rmse, wape
from energy_trading.forecast.models.base import IForecaster
from energy_trading.forecast.models.linear.random_forest_forecaster import RandomForestForecaster
from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster

PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
POST_2019_CUTOFF = datetime(2019, 1, 1, tzinfo=UTC)

HORIZON = int(os.getenv("ITER07_HORIZON", "38"))
FORECAST_HOUR = int(os.getenv("ITER07_FORECAST_HOUR", "10"))
N_FOLDS = int(os.getenv("ITER07_N_FOLDS", "10"))
TEST_FREQUENCY_DAYS = int(os.getenv("ITER07_TEST_FREQUENCY_DAYS", "19"))
MIN_TRAINING_SIZE = 168 * 4

RF_N_ESTIMATORS = int(os.getenv("ITER07_RF_N_ESTIMATORS", "64"))
RF_MAX_DEPTH = int(os.getenv("ITER07_RF_MAX_DEPTH", "14"))
RF_MIN_SAMPLES_LEAF = int(os.getenv("ITER07_RF_MIN_SAMPLES_LEAF", "24"))
RF_MAX_SAMPLES = float(os.getenv("ITER07_RF_MAX_SAMPLES", "0.7"))
RF_N_JOBS = int(os.getenv("ITER07_RF_N_JOBS", "-1"))

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter07_rf_upgrade/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"
TABLES_DIR = OUT_DIR / "solar_fold_tables"


GERMAN_HOLIDAY_DATES: set[str] = {
    "2019-01-01", "2019-04-19", "2019-04-22", "2019-05-01", "2019-05-30", "2019-06-10",
    "2019-10-03", "2019-12-24", "2019-12-25", "2019-12-26",
    "2020-01-01", "2020-04-10", "2020-04-13", "2020-05-01", "2020-05-21", "2020-06-01",
    "2020-10-03", "2020-12-24", "2020-12-25", "2020-12-26",
    "2021-01-01", "2021-04-02", "2021-04-05", "2021-05-01", "2021-05-13", "2021-05-24",
    "2021-10-03", "2021-12-24", "2021-12-25", "2021-12-26",
    "2022-01-01", "2022-04-15", "2022-04-18", "2022-05-01", "2022-05-26", "2022-06-06",
    "2022-10-03", "2022-12-24", "2022-12-25", "2022-12-26",
    "2023-01-01", "2023-04-07", "2023-04-10", "2023-05-01", "2023-05-18", "2023-05-29",
    "2023-10-03", "2023-12-24", "2023-12-25", "2023-12-26",
    "2024-01-01", "2024-03-29", "2024-04-01", "2024-05-01", "2024-05-09", "2024-05-20",
    "2024-10-03", "2024-12-24", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-04-18", "2025-04-21", "2025-05-01", "2025-05-29", "2025-06-09",
    "2025-10-03", "2025-12-24", "2025-12-25", "2025-12-26",
    "2026-01-01", "2026-04-03", "2026-04-06", "2026-05-01", "2026-05-14", "2026-05-25",
    "2026-10-03", "2026-12-24", "2026-12-25", "2026-12-26",
}


@dataclass(frozen=True)
class TargetConfig:
    key: str
    label: str
    quantity_name: str
    y_label: str
    feature_builder: Callable[[pl.DataFrame, str], pl.DataFrame] | None


def _is_holiday(date_str: str) -> bool:
    return date_str in GERMAN_HOLIDAY_DATES


def wind_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Feature builder for absolute wind MW targets."""
    y = pl.col(target_col)
    ds = pl.col("ds")
    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(48).alias("lag_48"),
        y.shift(72).alias("lag_72"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=72).alias("rolling_72h_mean"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
    )


def demand_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Feature builder for demand_relative."""
    ds = pl.col("ds")
    hour = ds.dt.hour().cast(pl.Float64)
    hour_in_week = ds.dt.weekday().cast(pl.Float64) * 24.0 + ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)
    date_strings = df["ds"].dt.strftime("%Y-%m-%d")
    holiday_flags = date_strings.map_elements(
        lambda d: 1.0 if _is_holiday(d) else 0.0,
        return_dtype=pl.Float64,
    )
    y = pl.col(target_col)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * hour_in_week / 168).sin().alias("dow_sin"),
        (2 * np.pi * hour_in_week / 168).cos().alias("dow_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean_norm"),
        holiday_flags.alias("is_holiday"),
    )


def load_market_data() -> pl.DataFrame:
    df = pl.read_parquet(PARQUET_PATH)
    return (
        df.filter(pl.col("timestamp") >= POST_2019_CUTOFF)
        .rename({"timestamp": "ds"})
        .sort("ds")
    )


def prepare_target_data(raw_df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    solar = raw_df.with_columns(
        (pl.col("gen_solar") / pl.col("cap_solar")).clip(0.0, 1.0).alias("solar_utilisation")
    )

    demand = raw_df.with_columns(
        pl.col("demand").rolling_mean(window_size=168).alias("rolling_7d_mean")
    ).with_columns(
        pl.when(pl.col("rolling_7d_mean") > 0)
        .then(pl.col("demand") / pl.col("rolling_7d_mean"))
        .otherwise(1.0)
        .clip(0.3, 3.0)
        .alias("demand_relative")
    )

    return {
        "solar": solar.select(["ds", "solar_utilisation"]).drop_nulls(),
        "wind_onshore": raw_df.select(["ds", pl.col("gen_wind_onshore").alias("wind_onshore_mw")]).drop_nulls(),
        "wind_offshore": raw_df.select(["ds", pl.col("gen_wind_offshore").alias("wind_offshore_mw")]).drop_nulls(),
        "demand": demand.select(["ds", "demand_relative"]).drop_nulls(),
    }


def make_ridge(config: TargetConfig) -> IForecaster:
    return RidgeForecaster(
        quantity_name=config.quantity_name,
        max_horizon=HORIZON,
        freq="1h",
        feature_builder=config.feature_builder,
        model_name_override=f"RidgeCV[{config.quantity_name}]",
    )


def make_rf(config: TargetConfig) -> IForecaster:
    return RandomForestForecaster(
        quantity_name=config.quantity_name,
        max_horizon=HORIZON,
        freq="1h",
        feature_builder=config.feature_builder,
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_samples=RF_MAX_SAMPLES,
        n_jobs=RF_N_JOBS,
        random_state=42,
        model_name_override=f"RF[{config.quantity_name}]",
    )


def metrics_rows(results: ValidationResults, target_key: str, model_key: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, metric in enumerate(results.metrics, 1):
        rows.append(
            {
                "target": target_key,
                "model": model_key,
                "fold": i,
                "test_timestamp": metric.test_timestamp.isoformat(),
                "wape": metric.wape,
                "bias": metric.bias,
                "mae": metric.mae,
                "rmse": metric.rmse,
                "mape": metric.mape,
            }
        )
    return rows


def aligned_validation_frame(
    results: ValidationResults,
    quantity_name: str,
    target_key: str,
    model_key: str,
) -> pl.DataFrame:
    actual = results.actuals.select(
        "fold",
        "test_timestamp",
        "ds",
        pl.col(quantity_name).alias("actual"),
    )
    forecast = results.forecasts.select(
        "fold",
        "ds",
        pl.col(quantity_name).alias("forecast"),
    )
    joined = actual.join(forecast, on=["fold", "ds"], how="inner").sort(["fold", "ds"])
    fold_frames: list[pl.DataFrame] = []
    for fold in sorted(joined["fold"].unique().to_list()):
        fold_df = joined.filter(pl.col("fold") == fold).sort("ds")
        fold_df = fold_df.with_columns(pl.Series("horizon", list(range(1, len(fold_df) + 1))))
        fold_frames.append(fold_df)
    return pl.concat(fold_frames).with_columns(
        (pl.col("forecast") - pl.col("actual")).alias("residual"),
        pl.lit(target_key).alias("target"),
        pl.lit(model_key).alias("model"),
    )


def save_fig(fig: plt.Figure, path: Path, saved_plots: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(str(path.relative_to(OUT_DIR)))


def plot_overall_wape(per_fold_df: pl.DataFrame, saved_plots: list[str]) -> None:
    pdf = per_fold_df.to_pandas()
    targets = list(dict.fromkeys(pdf["target"].tolist()))
    fig, axes = plt.subplots(len(targets), 1, figsize=(12, 3.2 * len(targets)), sharex=True)
    if len(targets) == 1:
        axes = [axes]

    for ax, target in zip(axes, targets, strict=False):
        sub = pdf[pdf["target"] == target]
        folds = sorted(sub["fold"].unique())
        x = np.arange(len(folds))
        width = 0.36
        for offset, model, color in [(-width / 2, "ridge", "#4c78a8"), (width / 2, "rf", "#f58518")]:
            model_sub = sub[sub["model"] == model].sort_values("fold")
            values = model_sub["wape"].to_numpy()
            ax.bar(x + offset, values, width=width, color=color, alpha=0.85, label=model.upper())
            ax.axhline(values.mean(), color=color, linestyle="--", linewidth=0.9)
        ax.set_title(f"{target}: fold-level WAPE")
        ax.set_ylabel("WAPE (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(f) for f in folds])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left")

    axes[-1].set_xlabel("Fold")
    fig.suptitle("Iter 7 Ridge vs Random Forest - Canonical 10-fold protocol", fontsize=13)
    fig.tight_layout()
    save_fig(fig, PLOTS_DIR / "plot_fold_wape_comparison_all_targets.png", saved_plots)


def plot_diagnostics(
    validator: ForecastValidator,
    results: ValidationResults,
    quantity_name: str,
    target_key: str,
    model_key: str,
    saved_plots: list[str],
) -> None:
    fig = validator.plot_diagnostics(results, quantity_name=quantity_name, figsize=(15, 10))
    fig.suptitle(f"Forecast diagnostics - {target_key} - {model_key}", fontsize=14)
    save_fig(fig, PLOTS_DIR / f"plot_diagnostics_{target_key}_{model_key}.png", saved_plots)


def plot_scatter(
    frame: pl.DataFrame,
    target_key: str,
    model_key: str,
    y_label: str,
    saved_plots: list[str],
    actual_col: str = "actual",
    forecast_col: str = "forecast",
    suffix: str = "",
    daylight_only: bool = False,
) -> None:
    plot_df = frame
    title_suffix = ""
    if daylight_only:
        plot_df = plot_df.filter(pl.col(actual_col) > 0.01)
        title_suffix = " daylight-only"
    x = plot_df[actual_col].to_numpy()
    y = plot_df[forecast_col].to_numpy()

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if len(x) >= 250:
        hb = ax.hexbin(x, y, gridsize=35, mincnt=1, cmap="viridis")
        fig.colorbar(hb, ax=ax, label="count")
    else:
        ax.scatter(x, y, s=12, alpha=0.5)
    mn = float(np.nanmin([x.min(), y.min()]))
    mx = float(np.nanmax([x.max(), y.max()]))
    ax.plot([mn, mx], [mn, mx], color="red", linestyle="--", linewidth=1)
    ax.set_xlabel(f"Actual {y_label}")
    ax.set_ylabel(f"Forecast {y_label}")
    ax.set_title(f"{target_key} {model_key}: forecast vs actual{title_suffix}")
    ax.grid(alpha=0.25)
    file_suffix = f"_{suffix}" if suffix else ""
    daylight_suffix = "_daylight" if daylight_only else ""
    save_fig(
        fig,
        PLOTS_DIR / f"plot_scatter_{target_key}_{model_key}{file_suffix}{daylight_suffix}.png",
        saved_plots,
    )


def fold_wape_rows(frame: pl.DataFrame, actual_col: str = "actual", forecast_col: str = "forecast") -> list[dict]:
    rows: list[dict] = []
    for fold in sorted(frame["fold"].unique().to_list()):
        sub = frame.filter(pl.col("fold") == fold)
        actual = sub[actual_col].to_numpy()
        forecast = sub[forecast_col].to_numpy()
        rows.append(
            {
                "fold": int(fold),
                "test_timestamp": sub["test_timestamp"][0].isoformat(),
                "wape": wape(actual, forecast),
                "bias": bias(actual, forecast),
                "mae": mae(actual, forecast),
                "rmse": rmse(actual, forecast),
            }
        )
    return rows


def plot_traces(
    frame: pl.DataFrame,
    target_key: str,
    model_key: str,
    y_label: str,
    saved_plots: list[str],
    actual_col: str = "actual",
    forecast_col: str = "forecast",
    suffix: str = "",
) -> None:
    fold_rows = fold_wape_rows(frame, actual_col=actual_col, forecast_col=forecast_col)
    ranked = sorted(fold_rows, key=lambda row: row["wape"])
    selected = [("best", ranked[0]), ("median", ranked[len(ranked) // 2]), ("worst", ranked[-1])]

    for rank_name, row in selected:
        fold = int(row["fold"])
        sub = frame.filter(pl.col("fold") == fold).sort("ds")
        fig, ax = plt.subplots(figsize=(11, 4.2))
        ax.plot(sub["horizon"].to_numpy(), sub[actual_col].to_numpy(), color="black", label="actual")
        ax.plot(
            sub["horizon"].to_numpy(),
            sub[forecast_col].to_numpy(),
            color="#f58518" if model_key == "rf" else "#4c78a8",
            linestyle="--",
            label=model_key.upper(),
        )
        ax.set_title(
            f"{target_key} {model_key}: {rank_name} fold {fold} "
            f"({row['wape']:.2f}% WAPE, {row['test_timestamp'][:10]})"
        )
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.25)
        ax.legend()
        file_suffix = f"_{suffix}" if suffix else ""
        save_fig(
            fig,
            PLOTS_DIR / f"plot_trace_{target_key}_{model_key}_{rank_name}{file_suffix}.png",
            saved_plots,
        )


def plot_bias_breakdown(
    frame: pl.DataFrame,
    target_key: str,
    model_key: str,
    y_label: str,
    saved_plots: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    bias_by_horizon = (
        frame.group_by("horizon")
        .agg(
            pl.col("residual").mean().alias("mean_residual"),
            pl.col("residual").std().alias("std_residual"),
            pl.len().alias("n"),
        )
        .sort("horizon")
    )
    by_hour = (
        frame.with_columns(pl.col("ds").dt.hour().alias("hour"))
        .group_by("hour")
        .agg(
            pl.col("residual").mean().alias("mean_residual"),
            pl.col("residual").std().alias("std_residual"),
            pl.len().alias("n"),
        )
        .sort("hour")
    )
    by_dow = (
        frame.with_columns(pl.col("ds").dt.weekday().alias("weekday"))
        .group_by("weekday")
        .agg(
            pl.col("residual").mean().alias("mean_residual"),
            pl.col("residual").std().alias("std_residual"),
            pl.len().alias("n"),
        )
        .sort("weekday")
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    ax.plot(bias_by_horizon["horizon"], bias_by_horizon["mean_residual"], marker="o", markersize=3)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_title("Residual bias by horizon")
    ax.set_xlabel("Horizon (h)")
    ax.set_ylabel(f"Forecast - actual ({y_label})")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(by_hour["hour"], by_hour["mean_residual"], marker="o", markersize=3)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_title("Residual bias by hour")
    ax.set_xlabel("Hour UTC")
    ax.set_ylabel(f"Forecast - actual ({y_label})")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.25)
    fig.suptitle(f"{target_key} {model_key}: residual structure")
    fig.tight_layout()
    save_fig(fig, PLOTS_DIR / f"plot_bias_{target_key}_{model_key}.png", saved_plots)

    if target_key == "demand":
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        weekdays = by_dow["weekday"].to_numpy()
        ax2.bar(weekdays, by_dow["mean_residual"].to_numpy(), color="#4c78a8", alpha=0.85)
        ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax2.set_xticks(range(1, 8))
        ax2.set_xticklabels(labels)
        ax2.set_title(f"Demand {model_key}: residual bias by day of week")
        ax2.set_ylabel("Forecast - actual (demand_relative)")
        ax2.grid(axis="y", alpha=0.25)
        save_fig(fig2, PLOTS_DIR / f"plot_bias_dow_{target_key}_{model_key}.png", saved_plots)

    return bias_by_horizon, by_hour, by_dow


def enrich_solar_frame(frame: pl.DataFrame, solar_meta: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.join(solar_meta, on="ds", how="left")
        .rename({"actual": "actual_utilisation", "forecast": "forecast_utilisation_raw"})
        .with_columns(
            pl.col("forecast_utilisation_raw").clip(0.0, 1.0).alias("forecast_utilisation"),
            pl.col("gen_solar").alias("actual_mw"),
            (pl.col("forecast_utilisation_raw").clip(0.0, 1.0) * pl.col("cap_solar")).alias("forecast_mw"),
        )
        .with_columns(
            (pl.col("forecast_utilisation") - pl.col("actual_utilisation")).alias("residual_utilisation"),
            (pl.col("forecast_mw") - pl.col("actual_mw")).alias("residual_mw"),
        )
    )


def save_solar_tables(solar_frames: dict[str, pl.DataFrame]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        "ds",
        "actual_utilisation",
        "forecast_utilisation",
        "cap_solar",
        "actual_mw",
        "forecast_mw",
        "forecast_utilisation_raw",
        "fold",
        "horizon",
        "test_timestamp",
    ]
    for model_key, frame in solar_frames.items():
        frame.select(required).write_csv(TABLES_DIR / f"solar_{model_key}_all_folds.csv")
        for fold in sorted(frame["fold"].unique().to_list()):
            frame.filter(pl.col("fold") == fold).select(required).write_csv(
                TABLES_DIR / f"solar_{model_key}_fold{int(fold):02d}.csv"
            )


def plot_solar_specials(  # noqa: PLR0912, PLR0915
    solar_frames: dict[str, pl.DataFrame],
    saved_plots: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    fold_rows: list[dict[str, object]] = []
    bucket_rows: list[dict[str, object]] = []

    for model_key, frame in solar_frames.items():
        for row in fold_wape_rows(frame, "actual_utilisation", "forecast_utilisation"):
            row.update({"model": model_key, "metric_view": "utilisation_clipped"})
            fold_rows.append(row)
        for row in fold_wape_rows(frame, "actual_mw", "forecast_mw"):
            row.update({"model": model_key, "metric_view": "mw"})
            fold_rows.append(row)

        bucketed = frame.with_columns(
            pl.when(pl.col("actual_utilisation") <= 0.01)
            .then(pl.lit("zero_night"))
            .when(pl.col("actual_utilisation") <= 0.2)
            .then(pl.lit("0.01_0.2"))
            .when(pl.col("actual_utilisation") <= 0.4)
            .then(pl.lit("0.2_0.4"))
            .when(pl.col("actual_utilisation") <= 0.6)
            .then(pl.lit("0.4_0.6"))
            .when(pl.col("actual_utilisation") <= 0.8)
            .then(pl.lit("0.6_0.8"))
            .otherwise(pl.lit("0.8_1.0"))
            .alias("actual_utilisation_bucket")
        )
        for bucket in bucketed["actual_utilisation_bucket"].unique().to_list():
            sub = bucketed.filter(pl.col("actual_utilisation_bucket") == bucket)
            bucket_rows.append(
                {
                    "model": model_key,
                    "bucket": bucket,
                    "n": len(sub),
                    "mean_actual_utilisation": float(sub["actual_utilisation"].mean()),
                    "mean_forecast_utilisation": float(sub["forecast_utilisation"].mean()),
                    "mean_residual_utilisation": float(sub["residual_utilisation"].mean()),
                    "mae_utilisation": mae(
                        sub["actual_utilisation"].to_numpy(),
                        sub["forecast_utilisation"].to_numpy(),
                    ),
                    "wape_utilisation": wape(
                        sub["actual_utilisation"].to_numpy(),
                        sub["forecast_utilisation"].to_numpy(),
                    ),
                }
            )

    solar_fold_df = pl.DataFrame(fold_rows)
    solar_bucket_df = pl.DataFrame(bucket_rows).sort(["model", "bucket"])

    pdf = solar_fold_df.to_pandas()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    for ax, metric_view, title in [
        (axes[0], "utilisation_clipped", "Solar utilisation WAPE by fold"),
        (axes[1], "mw", "Solar MW WAPE by fold"),
    ]:
        sub = pdf[pdf["metric_view"] == metric_view]
        folds = sorted(sub["fold"].unique())
        x = np.arange(len(folds))
        width = 0.36
        for offset, model_key, color in [(-width / 2, "ridge", "#4c78a8"), (width / 2, "rf", "#f58518")]:
            values = sub[sub["model"] == model_key].sort_values("fold")["wape"].to_numpy()
            ax.bar(x + offset, values, width=width, color=color, alpha=0.85, label=model_key.upper())
            ax.axhline(values.mean(), color=color, linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_ylabel("WAPE (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(fold) for fold in folds])
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    axes[0].set_xlabel("Fold")
    axes[1].set_xlabel("Fold")
    fig.tight_layout()
    save_fig(fig, PLOTS_DIR / "plot_solar_fold_wape_utilisation_and_mw.png", saved_plots)

    for metric, actual_col, forecast_col, y_label in [
        ("utilisation", "actual_utilisation", "forecast_utilisation", "solar utilisation"),
        ("mw", "actual_mw", "forecast_mw", "solar MW"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for row, daylight_only in enumerate([False, True]):
            for col, model_key in enumerate(["ridge", "rf"]):
                frame = solar_frames[model_key]
                plot_df = frame.filter(pl.col(actual_col) > 0.01) if daylight_only else frame
                x = plot_df[actual_col].to_numpy()
                y = plot_df[forecast_col].to_numpy()
                ax = axes[row, col]
                if len(x) >= 250:
                    ax.hexbin(x, y, gridsize=35, mincnt=1, cmap="viridis")
                else:
                    ax.scatter(x, y, s=12, alpha=0.5)
                mn = float(np.nanmin([x.min(), y.min()]))
                mx = float(np.nanmax([x.max(), y.max()]))
                ax.plot([mn, mx], [mn, mx], color="red", linestyle="--", linewidth=1)
                scope = "daylight-only" if daylight_only else "all-hours"
                ax.set_title(f"{model_key.upper()} {scope}")
                ax.set_xlabel(f"Actual {y_label}")
                ax.set_ylabel(f"Forecast {y_label}")
                ax.grid(alpha=0.25)
        fig.suptitle(f"Solar {metric}: forecast vs actual")
        fig.tight_layout()
        save_fig(fig, PLOTS_DIR / f"plot_solar_scatter_{metric}_all_and_daylight.png", saved_plots)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bucket_pdf = solar_bucket_df.to_pandas()
    bucket_order = ["zero_night", "0.01_0.2", "0.2_0.4", "0.4_0.6", "0.6_0.8", "0.8_1.0"]
    x = np.arange(len(bucket_order))
    width = 0.36
    for offset, model_key, color in [(-width / 2, "ridge", "#4c78a8"), (width / 2, "rf", "#f58518")]:
        values = []
        for bucket in bucket_order:
            sub = bucket_pdf[(bucket_pdf["model"] == model_key) & (bucket_pdf["bucket"] == bucket)]
            values.append(float(sub["mean_residual_utilisation"].iloc[0]) if len(sub) else np.nan)
        ax.bar(x + offset, values, width=width, color=color, alpha=0.85, label=model_key.upper())
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_order, rotation=25, ha="right")
    ax.set_ylabel("Mean residual utilisation")
    ax.set_title("Solar binned error by actual utilisation bucket")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, PLOTS_DIR / "plot_solar_binned_error_by_actual_utilisation.png", saved_plots)

    for model_key, frame in solar_frames.items():
        plot_traces(
            frame,
            "solar",
            model_key,
            "Solar MW",
            saved_plots,
            actual_col="actual_mw",
            forecast_col="forecast_mw",
            suffix="mw",
        )

    return solar_fold_df, solar_bucket_df


def choose_model(summary_by_target: dict[str, dict[str, float]], per_fold_df: pl.DataFrame) -> dict[str, str]:
    choices: dict[str, str] = {}
    for target, stats in summary_by_target.items():
        delta = stats["ridge_mean_wape"] - stats["rf_mean_wape"]
        rf_stable = stats["rf_std_wape"] <= max(stats["ridge_std_wape"] * 1.15, stats["ridge_std_wape"] + 0.25)
        if target == "solar":
            late = per_fold_df.filter((pl.col("target") == "solar") & (pl.col("fold").is_in([9, 10])))
            ridge_late = late.filter(pl.col("model") == "ridge")["wape"].to_numpy()
            rf_late = late.filter(pl.col("model") == "rf")["wape"].to_numpy()
            autumn_ok = bool(np.all(rf_late <= ridge_late + 0.5))
            choices[target] = "rf" if delta >= 0.5 and rf_stable and autumn_ok else "ridge"
        else:
            choices[target] = "rf" if delta >= 0.5 and rf_stable else "ridge"
    return choices


def main() -> None:  # noqa: PLR0915
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    saved_plots: list[str] = []

    print(f"Outputs -> {OUT_DIR}")
    print(
        "RF config: "
        f"n_estimators={RF_N_ESTIMATORS}, max_depth={RF_MAX_DEPTH}, "
        f"min_samples_leaf={RF_MIN_SAMPLES_LEAF}, max_samples={RF_MAX_SAMPLES}"
    )

    raw_df = load_market_data()
    target_data = prepare_target_data(raw_df)
    solar_meta = raw_df.select(["ds", "cap_solar", "gen_solar"])
    print(f"Loaded post-2019 rows: {len(raw_df):,}")

    configs = [
        TargetConfig("solar", "Solar utilisation", "solar_utilisation", "utilisation", None),
        TargetConfig("wind_onshore", "Wind onshore MW", "wind_onshore_mw", "MW", wind_feature_builder),
        TargetConfig("wind_offshore", "Wind offshore MW", "wind_offshore_mw", "MW", wind_feature_builder),
        TargetConfig("demand", "Demand relative", "demand_relative", "demand_relative", demand_feature_builder),
    ]

    validator = ForecastValidator(
        forecast_hour=FORECAST_HOUR,
        forecast_horizon=HORIZON,
        n_test_periods=N_FOLDS,
        test_frequency_days=TEST_FREQUENCY_DAYS,
        min_training_size=MIN_TRAINING_SIZE,
    )

    all_metrics_rows: list[dict[str, object]] = []
    all_frames: list[pl.DataFrame] = []
    bias_horizon_rows: list[pl.DataFrame] = []
    bias_hour_rows: list[pl.DataFrame] = []
    bias_dow_rows: list[pl.DataFrame] = []
    for config in configs:
        data_df = target_data[config.key]
        print(f"\n=== {config.label} ({len(data_df):,} rows) ===")
        for model_key, forecaster in [("ridge", make_ridge(config)), ("rf", make_rf(config))]:
            print(f"\nRunning {model_key.upper()} for {config.key}")
            results = validator.validate(forecaster, data_df, quantity_name=config.quantity_name)
            validator.print_summary(results)
            all_metrics_rows.extend(metrics_rows(results, config.key, model_key))
            frame = aligned_validation_frame(results, config.quantity_name, config.key, model_key)
            all_frames.append(frame)

            plot_diagnostics(validator, results, config.quantity_name, config.key, model_key, saved_plots)
            plot_scatter(frame, config.key, model_key, config.y_label, saved_plots)
            plot_traces(frame, config.key, model_key, config.y_label, saved_plots)
            by_horizon, by_hour, by_dow = plot_bias_breakdown(
                frame,
                config.key,
                model_key,
                config.y_label,
                saved_plots,
            )
            bias_horizon_rows.append(by_horizon.with_columns(pl.lit(config.key).alias("target"), pl.lit(model_key).alias("model")))
            bias_hour_rows.append(by_hour.with_columns(pl.lit(config.key).alias("target"), pl.lit(model_key).alias("model")))
            bias_dow_rows.append(by_dow.with_columns(pl.lit(config.key).alias("target"), pl.lit(model_key).alias("model")))

    per_fold_df = pl.DataFrame(all_metrics_rows)
    per_fold_df.write_csv(OUT_DIR / "per_fold_results.csv")
    all_validation_points = pl.concat(all_frames)
    all_validation_points.write_parquet(OUT_DIR / "validation_points.parquet")

    plot_overall_wape(per_fold_df, saved_plots)
    pl.concat(bias_horizon_rows).write_csv(OUT_DIR / "bias_by_horizon.csv")
    pl.concat(bias_hour_rows).write_csv(OUT_DIR / "bias_by_hour.csv")
    pl.concat(bias_dow_rows).write_csv(OUT_DIR / "bias_by_dow.csv")

    summary_rows: list[dict[str, object]] = []
    summary_by_target: dict[str, dict[str, float]] = {}
    for config in configs:
        row: dict[str, object] = {"target": config.key, "label": config.label}
        for model_key in ["ridge", "rf"]:
            sub = per_fold_df.filter((pl.col("target") == config.key) & (pl.col("model") == model_key))
            row[f"{model_key}_mean_wape"] = float(sub["wape"].mean())
            row[f"{model_key}_std_wape"] = float(sub["wape"].std(ddof=0))
            row[f"{model_key}_mean_bias"] = float(sub["bias"].mean())
        row["delta_ridge_minus_rf"] = float(row["ridge_mean_wape"]) - float(row["rf_mean_wape"])
        summary_rows.append(row)
        summary_by_target[config.key] = {
            "ridge_mean_wape": float(row["ridge_mean_wape"]),
            "ridge_std_wape": float(row["ridge_std_wape"]),
            "rf_mean_wape": float(row["rf_mean_wape"]),
            "rf_std_wape": float(row["rf_std_wape"]),
        }

    choices = choose_model(summary_by_target, per_fold_df)
    comparison_rows = []
    for row in summary_rows:
        target = str(row["target"])
        row["decision"] = choices[target]
        comparison_rows.append(row)
    comparison_df = pl.DataFrame(comparison_rows)
    comparison_df.write_csv(OUT_DIR / "comparison_table.csv")

    solar_frames = {
        "ridge": enrich_solar_frame(
            all_validation_points.filter((pl.col("target") == "solar") & (pl.col("model") == "ridge")),
            solar_meta,
        ),
        "rf": enrich_solar_frame(
            all_validation_points.filter((pl.col("target") == "solar") & (pl.col("model") == "rf")),
            solar_meta,
        ),
    }
    save_solar_tables(solar_frames)
    solar_fold_df, solar_bucket_df = plot_solar_specials(solar_frames, saved_plots)
    solar_fold_df.write_csv(OUT_DIR / "solar_utilisation_and_mw_per_fold.csv")
    solar_bucket_df.write_csv(OUT_DIR / "solar_binned_error_by_actual_utilisation.csv")

    for model_key, frame in solar_frames.items():
        plot_scatter(
            frame,
            "solar",
            model_key,
            "utilisation",
            saved_plots,
            actual_col="actual_utilisation",
            forecast_col="forecast_utilisation",
            suffix="utilisation_physical",
        )
        plot_scatter(
            frame,
            "solar",
            model_key,
            "utilisation",
            saved_plots,
            actual_col="actual_utilisation",
            forecast_col="forecast_utilisation",
            suffix="utilisation_physical",
            daylight_only=True,
        )
        plot_scatter(
            frame,
            "solar",
            model_key,
            "MW",
            saved_plots,
            actual_col="actual_mw",
            forecast_col="forecast_mw",
            suffix="mw",
        )
        plot_scatter(
            frame,
            "solar",
            model_key,
            "MW",
            saved_plots,
            actual_col="actual_mw",
            forecast_col="forecast_mw",
            suffix="mw",
            daylight_only=True,
        )

    plots_list = "\n".join(f"- plots/{path}" if not path.startswith("plots/") else f"- {path}" for path in saved_plots)
    table_text = comparison_df.to_pandas().to_string(index=False)
    solar_mw_summary = (
        solar_fold_df.group_by(["model", "metric_view"])
        .agg(
            pl.col("wape").mean().alias("mean_wape"),
            pl.col("wape").std(ddof=0).alias("std_wape"),
        )
        .sort(["model", "metric_view"])
    )

    decision_lines = []
    for row in comparison_rows:
        target = str(row["target"])
        decision = str(row["decision"])
        delta = float(row["delta_ridge_minus_rf"])
        reason = "RF lower mean WAPE with acceptable fold stability" if decision == "rf" else "Ridge retained"
        if target == "solar" and decision == "ridge":
            reason = "Ridge retained because RF did not clear mean-WAPE and autumn-fold stability gate"
        decision_lines.append(f"- {target}: {decision.upper()} ({reason}; delta Ridge-RF={delta:+.2f} pp)")

    summary = textwrap.dedent(
        f"""
        Iter 7 - Random forest upgrade/control comparison
        ==================================================
        Data: DE_LU post-2019, {len(raw_df):,} rows
        Protocol: ForecastValidator, {N_FOLDS} folds, horizon={HORIZON}h,
          forecast_hour={FORECAST_HOUR}, test_frequency_days={TEST_FREQUENCY_DAYS}
        RF config: n_estimators={RF_N_ESTIMATORS}, max_depth={RF_MAX_DEPTH},
          min_samples_leaf={RF_MIN_SAMPLES_LEAF}, max_samples={RF_MAX_SAMPLES}

        Comparison table:
        {table_text}

        Solar physical-output summary:
        {solar_mw_summary.to_pandas().to_string(index=False)}

        Decisions:
        {chr(10).join(decision_lines)}

        Files:
        - comparison_table.csv
        - per_fold_results.csv
        - validation_points.parquet
        - bias_by_horizon.csv
        - bias_by_hour.csv
        - bias_by_dow.csv
        - solar_utilisation_and_mw_per_fold.csv
        - solar_binned_error_by_actual_utilisation.csv
        - solar_fold_tables/solar_ridge_all_folds.csv
        - solar_fold_tables/solar_rf_all_folds.csv
        - solar_fold_tables/solar_ridge_foldXX.csv and solar_rf_foldXX.csv

        Plots saved:
        {plots_list}
        """
    ).strip()
    (OUT_DIR / "summary.txt").write_text(summary)

    print("\n" + summary)
    print(f"\nDone. Results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
