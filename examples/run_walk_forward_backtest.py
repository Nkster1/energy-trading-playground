"""Walk-forward forecast backtest with greedy and MIP battery PnL scoring."""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning, module="statsforecast.*")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from energy_trading.evaluation.metrics import compute_all_metrics
from energy_trading.evaluation.pnl import greedy_pnl, mip_pnl
from energy_trading.forecast.models.base import ForecastResult
from energy_trading.optimization.battery_optimizer import BatteryOptimizer
from energy_trading.types import BatterySpec
from walk_forward_common import DEFAULT_MARKET_DATA_PATH, MODEL_HELP, fit_and_predict_model, load_market_data


DEFAULT_DATA_PATH = DEFAULT_MARKET_DATA_PATH
DEFAULT_OUTPUT_ROOT = Path("data/walk_forward_backtest")


@dataclass(frozen=True)
class BacktestConfig:
    data_path: Path
    output_root: Path
    models: list[str]
    train_days: int
    backtest_days: int
    horizon_hours: int
    step_hours: int
    battery_capacity_mwh: float
    battery_power_mw: float
    degradation_cost_per_mwh: float
    percentiles: float
    round_trip_efficiency: float


def main() -> None:
    config = parse_args()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Walk-forward forecast backtest")
    print("=" * 60)
    print(f"Data: {config.data_path}")
    print(f"Models: {', '.join(config.models)}")
    print(f"Train window: {config.train_days} days")
    print(f"Backtest window: {config.backtest_days} days")
    print(f"Horizon: {config.horizon_hours} hours")
    print(f"Output: {output_dir}")

    data = load_market_data(config.data_path)
    fold_rows, forecast_rows = run_backtest(data, config)

    fold_metrics = pd.DataFrame(fold_rows)
    forecasts = pd.DataFrame(forecast_rows)
    model_metrics = summarize_model_metrics(fold_metrics)
    daily_pnl = build_daily_pnl(fold_metrics)

    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    forecasts.to_csv(output_dir / "forecasts.csv", index=False)
    model_metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    daily_pnl.to_csv(output_dir / "daily_pnl.csv", index=False)

    plot_cumulative_pnl(daily_pnl, output_dir / "cumulative_pnl.png")
    plot_model_comparison(model_metrics, output_dir / "model_metric_comparison.png")
    plot_forecast_sample(forecasts, output_dir / "forecast_vs_actual_sample.png")
    write_markdown_summary(config, output_dir, model_metrics, fold_metrics)

    print("\nSummary")
    print("=" * 60)
    print(format_model_table(model_metrics))
    print(f"\nWrote artifacts to: {output_dir}")


def parse_args() -> BacktestConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--models",
        default="seasonal_naive,mstl,sarimax,xgboost,perfect",
        help=MODEL_HELP,
    )
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument("--backtest-days", type=int, default=7)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--step-hours", type=int, default=24)
    parser.add_argument("--battery-capacity-mwh", type=float, default=2.0)
    parser.add_argument("--battery-power-mw", type=float, default=1.0)
    parser.add_argument("--degradation-cost-per-mwh", type=float, default=0.0)
    parser.add_argument("--percentiles", type=float, default=0.33)
    parser.add_argument("--round-trip-efficiency", type=float, default=0.90)
    args = parser.parse_args()

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    return BacktestConfig(
        data_path=args.data_path,
        output_root=args.output_root,
        models=models,
        train_days=args.train_days,
        backtest_days=args.backtest_days,
        horizon_hours=args.horizon_hours,
        step_hours=args.step_hours,
        battery_capacity_mwh=args.battery_capacity_mwh,
        battery_power_mw=args.battery_power_mw,
        degradation_cost_per_mwh=args.degradation_cost_per_mwh,
        percentiles=args.percentiles,
        round_trip_efficiency=args.round_trip_efficiency,
    )


def run_backtest(data: pl.DataFrame, config: BacktestConfig) -> tuple[list[dict], list[dict]]:
    train_hours = config.train_days * 24
    backtest_hours = config.backtest_days * 24
    min_required = train_hours + config.horizon_hours
    if len(data) < min_required:
        raise ValueError(f"Need at least {min_required} rows, got {len(data)}")

    backtest_start = max(train_hours, len(data) - backtest_hours)
    fold_starts = range(backtest_start, len(data) - config.horizon_hours + 1, config.step_hours)

    fold_rows: list[dict] = []
    forecast_rows: list[dict] = []

    for fold_id, test_start in enumerate(fold_starts, start=1):
        train_start = test_start - train_hours
        train_df = data.slice(train_start, train_hours)
        actual_df = data.slice(test_start, config.horizon_hours)
        fold_start_ds = actual_df["ds"][0]

        print(f"\nFold {fold_id}: forecast starts {fold_start_ds}")

        battery = make_backtest_battery(config)

        for requested_model_key in config.models:
            model_key = requested_model_key.lower()
            model_label = model_key
            fit_time_s = 0.0
            predict_time_s = 0.0

            try:
                forecast_run = fit_and_predict_model(model_key, train_df, actual_df, config.horizon_hours)
                normalized_model_key = forecast_run.model_key
                model_label = forecast_run.model_name
                result = forecast_run.result
                fit_time_s = forecast_run.fit_time_s
                predict_time_s = forecast_run.predict_time_s

                actual = actual_df["price"].to_numpy()
                predicted = result.get_point_forecast().to_numpy()
                metrics = compute_all_metrics(actual, predicted)

                g_pnl = greedy_pnl(actual, predicted, battery, config.percentiles)
                mip_result = calculate_mip_pnl(actual_df, result, battery, config)

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": normalized_model_key,
                    "model_name": model_label,
                    "status": "ok",
                    "pnl_eur": mip_result["mip_realized_pnl_eur"],
                    "greedy_pnl_eur": g_pnl,
                    **mip_result,
                    "fit_time_s": fit_time_s,
                    "predict_time_s": predict_time_s,
                    "error": "",
                    **metrics,
                })

                append_forecast_rows(
                    forecast_rows,
                    fold_id,
                    fold_start_ds,
                    normalized_model_key,
                    model_label,
                    actual_df,
                    predicted,
                )
                print(
                    f"  {model_label}: "
                    f"MIP PnL={mip_result['mip_realized_pnl_eur']:,.2f} EUR, "
                    f"Greedy PnL={g_pnl:,.2f} EUR, "
                    f"WAPE={metrics['wape']:.2f}%"
                )

            except Exception as exc:  # Keep the backtest running and report failures.
                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": model_label,
                    "status": "failed",
                    "pnl_eur": np.nan,
                    "greedy_pnl_eur": np.nan,
                    "mip_realized_pnl_eur": np.nan,
                    "mip_forecast_objective_eur": np.nan,
                    "mip_solve_time_s": np.nan,
                    "mip_total_charge_mwh": np.nan,
                    "mip_total_discharge_mwh": np.nan,
                    "mip_final_soc_mwh": np.nan,
                    "mip_degradation_cost_eur": np.nan,
                    "fit_time_s": fit_time_s,
                    "predict_time_s": predict_time_s,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wape": np.nan,
                    "bias": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "pinball_loss_p50": np.nan,
                })
                print(f"  {model_key}: FAILED ({type(exc).__name__}: {exc})")

    return fold_rows, forecast_rows


def make_backtest_battery(config: BacktestConfig) -> BatterySpec:
    per_leg_efficiency = float(np.sqrt(config.round_trip_efficiency))
    return BatterySpec(
        name="Backtest_Battery",
        capacity_mwh=config.battery_capacity_mwh,
        initial_soc_mwh=config.battery_capacity_mwh / 2,
        max_charge_power_mw=config.battery_power_mw,
        max_discharge_power_mw=config.battery_power_mw,
        eff_charge=per_leg_efficiency,
        eff_discharge=per_leg_efficiency,
        min_soc_mwh=0.0,
        max_soc_mwh=config.battery_capacity_mwh,
        degradation_cost_per_mwh=config.degradation_cost_per_mwh,
        max_cycles_per_day=None,
    )


def calculate_mip_pnl(
    actual_df: pl.DataFrame, forecast_result: ForecastResult, battery: BatterySpec, config: BacktestConfig
) -> dict:
    opt_input = forecast_result.to_single()
    result = BatteryOptimizer(batteries=[battery], optimization_input=opt_input).solve()

    actual_prices = actual_df["price"].to_numpy()
    charge = result.charge[0, 0, :]
    discharge = result.discharge[0, 0, :]
    soc = result.soc[0, 0, :]

    realized_pnl = mip_pnl(actual_prices, charge, discharge, config.degradation_cost_per_mwh)
    degradation_cost = float(config.degradation_cost_per_mwh * np.sum(charge + discharge))

    return {
        "mip_realized_pnl_eur": realized_pnl,
        "mip_forecast_objective_eur": float(result.objective_value),
        "mip_solve_time_s": float(result.solve_time),
        "mip_total_charge_mwh": float(np.sum(charge)),
        "mip_total_discharge_mwh": float(np.sum(discharge)),
        "mip_final_soc_mwh": float(soc[-1]),
        "mip_degradation_cost_eur": degradation_cost,
    }


def append_forecast_rows(
    forecast_rows: list[dict],
    fold_id: int,
    fold_start_ds,
    model_key: str,
    model_label: str,
    actual_df: pl.DataFrame,
    predicted: np.ndarray,
) -> None:
    actual_values = actual_df["price"].to_numpy()
    timestamps = actual_df["ds"].to_list()
    for horizon_idx, (ds, actual, pred) in enumerate(zip(timestamps, actual_values, predicted, strict=True), start=1):
        forecast_rows.append({
            "fold_id": fold_id,
            "fold_start": fold_start_ds,
            "horizon_hour": horizon_idx,
            "ds": ds,
            "model_key": model_key,
            "model_name": model_label,
            "actual_price": actual,
            "predicted_price": pred,
            "error": pred - actual,
        })


def summarize_model_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    ok = fold_metrics[fold_metrics["status"] == "ok"].copy()
    failures = fold_metrics.groupby("model_key")["status"].apply(lambda s: int((s != "ok").sum())).rename("failures")

    if ok.empty:
        return pd.DataFrame()

    summary = (
        ok
        .groupby(["model_key", "model_name"], as_index=False)
        .agg(
            n_folds=("fold_id", "nunique"),
            total_pnl_eur=("pnl_eur", "sum"),
            avg_daily_pnl_eur=("pnl_eur", "mean"),
            total_greedy_pnl_eur=("greedy_pnl_eur", "sum"),
            avg_mip_solve_time_s=("mip_solve_time_s", "mean"),
            total_mip_charge_mwh=("mip_total_charge_mwh", "sum"),
            total_mip_discharge_mwh=("mip_total_discharge_mwh", "sum"),
            mean_wape=("wape", "mean"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_bias=("bias", "mean"),
            avg_fit_time_s=("fit_time_s", "mean"),
            avg_predict_time_s=("predict_time_s", "mean"),
        )
        .merge(failures.reset_index(), on="model_key", how="left")
        .sort_values("total_pnl_eur", ascending=False)
    )

    baseline = summary.loc[summary["model_key"] == "seasonal_naive", "total_pnl_eur"]
    perfect = summary.loc[summary["model_key"] == "perfect", "total_pnl_eur"]

    baseline_pnl = float(baseline.iloc[0]) if not baseline.empty else np.nan
    perfect_pnl = float(perfect.iloc[0]) if not perfect.empty else np.nan
    summary["pnl_vs_seasonal_naive_eur"] = summary["total_pnl_eur"] - baseline_pnl
    summary["gap_to_perfect_eur"] = perfect_pnl - summary["total_pnl_eur"]
    return summary


def build_daily_pnl(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    ok = fold_metrics[fold_metrics["status"] == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()

    ok["fold_start"] = pd.to_datetime(ok["fold_start"])
    ok = ok.sort_values(["model_key", "fold_start"])
    ok["cumulative_pnl_eur"] = ok.groupby("model_key")["pnl_eur"].cumsum()
    return ok[["fold_id", "fold_start", "model_key", "model_name", "pnl_eur", "cumulative_pnl_eur"]]


def plot_cumulative_pnl(daily_pnl: pd.DataFrame, output_path: Path) -> None:
    if daily_pnl.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    for model_key, group in daily_pnl.groupby("model_key"):
        ax.plot(group["fold_start"], group["cumulative_pnl_eur"], marker="o", label=model_key)
    ax.set_title("Cumulative MIP Battery PnL")
    ax.set_xlabel("Fold start")
    ax.set_ylabel("Cumulative PnL (EUR)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(model_metrics: pd.DataFrame, output_path: Path) -> None:
    if model_metrics.empty:
        return

    ordered = model_metrics.sort_values("total_pnl_eur", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].barh(ordered["model_key"], ordered["total_pnl_eur"])
    axes[0].set_title("Total MIP PnL")
    axes[0].set_xlabel("EUR")
    axes[0].grid(axis="x", alpha=0.3)

    wape_ordered = model_metrics.sort_values("mean_wape", ascending=False)
    axes[1].barh(wape_ordered["model_key"], wape_ordered["mean_wape"])
    axes[1].set_title("Mean WAPE")
    axes[1].set_xlabel("%")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_forecast_sample(forecasts: pd.DataFrame, output_path: Path) -> None:
    if forecasts.empty:
        return

    sample_fold = forecasts["fold_id"].max()
    sample = forecasts[forecasts["fold_id"] == sample_fold].copy()
    sample["ds"] = pd.to_datetime(sample["ds"])

    fig, ax = plt.subplots(figsize=(12, 6))
    actual = sample.drop_duplicates("ds").sort_values("ds")
    ax.plot(actual["ds"], actual["actual_price"], color="black", linewidth=2.2, label="actual")

    for model_key, group in sample.groupby("model_key"):
        ordered = group.sort_values("ds")
        ax.plot(ordered["ds"], ordered["predicted_price"], marker="o", linewidth=1.4, label=model_key)

    ax.set_title(f"Forecast vs Actual Sample (fold {sample_fold})")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_markdown_summary(
    config: BacktestConfig,
    output_dir: Path,
    model_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> None:
    lines = [
        "# Walk-Forward Backtest Summary",
        "",
        f"- Data: `{config.data_path}`",
        f"- Models: `{', '.join(config.models)}`",
        f"- Train window: {config.train_days} days",
        f"- Backtest window: {config.backtest_days} days",
        f"- Horizon: {config.horizon_hours} hours",
        f"- Step: {config.step_hours} hours",
        f"- Battery: {config.battery_capacity_mwh} MWh / {config.battery_power_mw} MW",
        f"- Degradation cost: {config.degradation_cost_per_mwh} EUR/MWh cycled",
        "",
        "## Model Ranking",
        "",
        format_model_table(model_metrics),
        "",
        "## Notes",
        "",
        "- `PerfectForecast(oracle)` is an upper-bound benchmark, not a deployable model.",
        "- Primary PnL is MIP-realized PnL: forecasted prices optimize dispatch; actual prices reprice the resulting schedule.",
        "- Greedy PnL is also stored in `fold_metrics.csv` and `model_metrics.csv` as a simpler comparison metric.",
        "- Better forecast accuracy does not always imply better trading PnL, so both views are reported.",
    ]

    failures = fold_metrics[fold_metrics["status"] != "ok"]
    if not failures.empty:
        lines.extend(["", "## Failures", ""])
        for _, row in failures.iterrows():
            lines.append(f"- Fold {row['fold_id']} `{row['model_key']}`: {row['error']}")

    (output_dir / "backtest_summary.md").write_text("\n".join(lines) + "\n")


def format_model_table(model_metrics: pd.DataFrame) -> str:
    if model_metrics.empty:
        return "No successful model runs."

    headers = ["Model", "MIP PnL", "Greedy PnL", "PnL vs SN", "WAPE", "RMSE", "Fit Time", "MIP Time", "Failures"]
    rows = []
    for _, row in model_metrics.iterrows():
        rows.append([
            str(row["model_key"]),
            f"{row['total_pnl_eur']:.2f}",
            f"{row['total_greedy_pnl_eur']:.2f}",
            f"{row['pnl_vs_seasonal_naive_eur']:.2f}",
            f"{row['mean_wape']:.2f}",
            f"{row['mean_rmse']:.2f}",
            f"{row['avg_fit_time_s']:.2f}",
            f"{row['avg_mip_solve_time_s']:.3f}",
            str(int(row["failures"])),
        ])

    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(table)


if __name__ == "__main__":
    main()
