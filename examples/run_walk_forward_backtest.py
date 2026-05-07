"""
Walk-forward forecast backtest with greedy battery PnL scoring.

This example compares forecasting models on the local DE/LU market-data
snapshot. It evaluates both statistical forecast quality and downstream
economic value via SimpleBatterySimulator's greedy trading PnL.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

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
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.data.battery_model import BatterySpec
from energy_trading.data.optimization_input_trajectory import OptimizationInputTrajectory
from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.models.ml.mlforecast_xgboost import MLForecastXGBoost
from energy_trading.forecast.models.statistical.seasonal_naive import SeasonalNaive
from energy_trading.optimization.vectorized_optimizer import VectorizedBatteryOptimizer


DEFAULT_DATA_PATH = Path("DE_LU_market_data_20150101_20251001.parquet")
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


class PerfectForecast:
    """Oracle benchmark. This is not a deployable model."""

    model_name = "PerfectForecast(oracle)"

    def fit(self, train_df: pl.DataFrame) -> None:
        return None

    def predict_from_actuals(self, actual_df: pl.DataFrame) -> ForecastResult:
        return ForecastResult(
            forecast_df=actual_df.select(["ds", "price"]),
            quantity_name="price",
            freq="1h",
            model_name=self.model_name,
            training_time_seconds=0.0,
            training_samples=0,
        )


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
        help=(
            "Comma-separated model keys: seasonal_naive,mstl,sarimax,perfect,"
            "xgboost,xgboost_quantile,xgboost_tailweight,xgboost_combined"
        ),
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


def load_market_data(path: Path) -> pl.DataFrame:
    """Load local market data and normalize it for forecasters."""
    if not path.exists():
        raise FileNotFoundError(f"Market data not found: {path}")

    if path.suffix == ".parquet":
        raw_df = pl.read_parquet(path)
    elif path.suffix == ".csv":
        raw_df = pl.read_csv(path, try_parse_dates=True)
    else:
        raise ValueError(f"Unsupported data file type: {path}")

    if "timestamp" in raw_df.columns:
        raw_df = raw_df.rename({"timestamp": "ds"})
    elif "ds" in raw_df.columns:
        raw_df = raw_df
    else:
        raise ValueError("Expected timestamp index/column or ds column")

    if "price" not in raw_df.columns:
        raise ValueError("Expected a price column")

    if raw_df.schema["ds"].time_zone is not None:
        raw_df = raw_df.with_columns(pl.col("ds").dt.replace_time_zone(None))

    columns = ["ds", "price"]
    for col in ["demand", "gen_solar", "gen_wind_onshore", "gen_wind_offshore"]:
        if col in raw_df.columns:
            columns.append(col)

    return (
        raw_df.select(columns)
        .with_columns(pl.col(col).cast(pl.Float64, strict=False) for col in columns if col != "ds")
        .sort("ds")
        .unique(subset=["ds"], keep="first", maintain_order=True)
        .drop_nulls(subset=["price"])
        .fill_null(strategy="forward")
        .fill_null(strategy="backward")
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

        for model_key in config.models:
            model_key = model_key.lower()
            model_label = model_key
            fit_time = 0.0
            predict_time = 0.0

            try:
                fit_start = time.time()
                if model_key == "perfect":
                    model = PerfectForecast()
                    model.fit(train_df)
                    fit_time = time.time() - fit_start
                    predict_start = time.time()
                    result = model.predict_from_actuals(actual_df)
                    predict_time = time.time() - predict_start
                    model_label = model.model_name
                else:
                    model = make_model(model_key, config.horizon_hours)
                    model_label = model.model_name
                    if model_key.startswith("xgboost"):
                        with contextlib.redirect_stdout(io.StringIO()):
                            model.fit(train_df)
                    else:
                        model.fit(train_df)
                    fit_time = time.time() - fit_start

                    predict_start = time.time()
                    result = predict_model(model, model_key, actual_df, config.horizon_hours)
                    predict_time = time.time() - predict_start

                actual = actual_df["price"].to_numpy()
                predicted = result.get_point_forecast().to_numpy()
                metrics = compute_all_metrics(actual, predicted)
                pnl = simulated_trading_pnl(
                    actual,
                    predicted,
                    battery_capacity_mwh=config.battery_capacity_mwh,
                    battery_power_mw=config.battery_power_mw,
                    percentiles=config.percentiles,
                    round_trip_efficiency=config.round_trip_efficiency,
                )
                mip_result = calculate_mip_pnl(actual_df, result, config)

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": model_label,
                    "status": "ok",
                    "pnl_eur": mip_result["mip_realized_pnl_eur"],
                    "greedy_pnl_eur": pnl,
                    **mip_result,
                    "fit_time_s": fit_time,
                    "predict_time_s": predict_time,
                    "error": "",
                    **metrics,
                })

                append_forecast_rows(forecast_rows, fold_id, fold_start_ds, model_key, model_label, actual_df, predicted)
                print(
                    f"  {model_label}: "
                    f"MIP PnL={mip_result['mip_realized_pnl_eur']:,.2f} EUR, "
                    f"Greedy PnL={pnl:,.2f} EUR, "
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
                    "fit_time_s": fit_time,
                    "predict_time_s": predict_time,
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


_XGB_LAGS = list(range(1, 25)) + [48, 72, 96, 120, 144, 168, 192]
_XGB_BASE_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "min_child_weight": 5,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
}


def _make_xgboost(horizon: int, xgb_params: dict | None = None, tail_weight_alpha: float = 0.0, name: str | None = None) -> MLForecastXGBoost:
    return MLForecastXGBoost(
        quantity_name="price",
        max_horizon=horizon,
        freq="1h",
        lags=_XGB_LAGS,
        rolling_windows=[24, 168],
        xgb_params={**_XGB_BASE_PARAMS, **(xgb_params or {})},
        tail_weight_alpha=tail_weight_alpha,
        model_name_override=name,
    )


def make_model(model_key: str, horizon: int) -> IForecaster:
    factories: dict[str, Callable[[], IForecaster]] = {
        "seasonal_naive": lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        "mstl": make_mstl,
        "sarimax": make_sarimax,
        # Ablation A — baseline: MSE loss, no tail weighting
        "xgboost": lambda: _make_xgboost(horizon, name="XGB-mse"),
        # Ablation B — quantile loss at 0.80 (amplitude via objective)
        "xgboost_quantile": lambda: _make_xgboost(
            horizon,
            xgb_params={"objective": "reg:quantileerror", "quantile_alpha": 0.80},
            name="XGB-quantile(q=0.80)",
        ),
        # Ablation C — MSE loss + tail upweighting (amplitude via sample weights)
        "xgboost_tailweight": lambda: _make_xgboost(
            horizon,
            tail_weight_alpha=3.0,
            name="XGB-tailweight(a=3)",
        ),
        # Ablation D — quantile loss + tail upweighting combined
        "xgboost_combined": lambda: _make_xgboost(
            horizon,
            xgb_params={"objective": "reg:quantileerror", "quantile_alpha": 0.80},
            tail_weight_alpha=3.0,
            name="XGB-combined(q=0.80,tw=3)",
        ),
    }

    if model_key not in factories:
        raise ValueError(f"Unknown model key: {model_key}")
    return factories[model_key]()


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


def calculate_mip_pnl(actual_df: pl.DataFrame, forecast_result: ForecastResult, config: BacktestConfig) -> dict:
    battery = make_backtest_battery(config)
    opt_input = OptimizationInputTrajectory(
        forecast_df=forecast_result.forecast_df.select(["ds", "price"]).to_pandas(),
        freq="1h",
        quantity_name="price",
    )

    with contextlib.redirect_stdout(io.StringIO()):
        result = VectorizedBatteryOptimizer(batteries=[battery], forecasts=[opt_input]).solve()

    actual_prices = actual_df["price"].to_numpy()
    charge = result.charge[0, 0, :]
    discharge = result.discharge[0, 0, :]
    soc = result.soc[0, 0, :]

    gross_realized_pnl = float(np.sum((discharge - charge) * actual_prices))
    degradation_cost = float(config.degradation_cost_per_mwh * np.sum(charge + discharge))
    realized_pnl = gross_realized_pnl - degradation_cost

    return {
        "mip_realized_pnl_eur": realized_pnl,
        "mip_forecast_objective_eur": float(result.objective_value),
        "mip_solve_time_s": float(result.solve_time),
        "mip_total_charge_mwh": float(np.sum(charge)),
        "mip_total_discharge_mwh": float(np.sum(discharge)),
        "mip_final_soc_mwh": float(soc[-1]),
        "mip_degradation_cost_eur": degradation_cost,
    }


def make_mstl() -> IForecaster:
    from statsforecast.models import Naive

    from energy_trading.forecast.models.statistical.mstl import MSTLForecaster

    return MSTLForecaster(
        quantity_name="price",
        season_lengths=[24, 168],
        freq="1h",
        trend_forecaster=Naive(),
    )


def make_sarimax() -> IForecaster:
    from energy_trading.forecast.models.statistical.sarimax import SARIMAXForecaster

    return SARIMAXForecaster(
        quantity_name="price",
        covariate_names=[],
        seasonal_period=24,
        order=(1, 0, 1),
        seasonal_order=(0, 0, 0),
        freq="1h",
    )


def predict_model(model: IForecaster, model_key: str, actual_df: pl.DataFrame, horizon: int) -> ForecastResult:
    if model_key == "xgboost":
        return model.predict(horizon=horizon)
    return model.predict(horizon=horizon)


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
    for horizon_idx, (ds, actual, pred) in enumerate(zip(timestamps, actual_values, predicted), start=1):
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
        ok.groupby(["model_key", "model_name"], as_index=False)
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
        group = group.sort_values("ds")
        ax.plot(group["ds"], group["predicted_price"], marker="o", linewidth=1.4, label=model_key)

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
