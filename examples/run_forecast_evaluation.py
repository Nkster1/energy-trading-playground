"""Walk-forward forecast-only evaluation with descriptive plots.

This script mirrors the shape of examples/run_walk_forward_backtest.py, but stops
at forecast evaluation. It does not solve battery dispatch or compute PnL.

Artifacts are written to data/forecast_evaluation/<run_id>/:
- fold_metrics.csv
- forecasts.csv
- residuals.csv
- model_metrics.csv
- horizon_metrics.csv
- PNG plots
- forecast_evaluation_summary.md
"""

# ruff: noqa: E402, I001, PLR0915

from __future__ import annotations

import argparse
import contextlib
import io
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

from energy_trading.evaluation.metrics import (
    compute_all_metrics,
    coverage_probability,
    crps_ensemble,
    energy_score,
    interval_coverage_error,
    interval_width,
    mean_calibration_error,
    mean_pinball_loss,
    pinball_loss_by_horizon,
    quantile_calibration_by_horizon,
    weighted_interval_score,
)
from energy_trading.forecast.calibration import collect_rolling_origin_residuals
from energy_trading.forecast.models.base import ForecastResult
from energy_trading.forecast.scenarios import (
    QuantileInterpolatedScenarioGenerator,
    ResidualBlockBootstrapScenarioGenerator,
    ScenarioGenerationConfig,
)
from walk_forward_common import (
    DEFAULT_MARKET_DATA_PATH,
    MODEL_HELP,
    fit_and_predict_model,
    load_market_data,
    make_model,
)


DEFAULT_DATA_PATH = DEFAULT_MARKET_DATA_PATH
DEFAULT_OUTPUT_ROOT = Path("data/forecast_evaluation")
CENTRAL_INTERVAL_ALPHA = 0.10


@dataclass(frozen=True)
class ForecastEvaluationConfig:
    data_path: Path
    output_root: Path
    models: list[str]
    train_days: int
    evaluation_days: int
    horizon_hours: int
    step_hours: int
    n_scenarios: int
    min_calibration_folds: int
    calibration_days: int
    calibration_min_train_days: int
    calibration_step_hours: int
    max_calibration_origins: int | None
    center_residuals: bool
    random_seed: int


def main() -> None:
    config = parse_args()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Walk-forward forecast evaluation")
    print("=" * 60)
    print(f"Data: {config.data_path}")
    print(f"Models: {', '.join(config.models)}")
    print(f"Train window: {config.train_days} days")
    print(f"Evaluation window: {config.evaluation_days} days")
    print(f"Horizon: {config.horizon_hours} hours")
    print(f"Scenarios for probabilistic metrics: {config.n_scenarios}")
    print(
        "Calibration: "
        f"last {config.calibration_days} training days, "
        f"step {config.calibration_step_hours}h, "
        f"max origins {config.max_calibration_origins or 'all'}"
    )
    print(f"Output: {output_dir}")

    data = load_market_data(config.data_path)
    fold_rows, forecast_rows, residual_rows = run_forecast_evaluation(data, config)

    fold_metrics = pd.DataFrame(fold_rows)
    forecasts = pd.DataFrame(forecast_rows)
    residuals = pd.DataFrame(residual_rows)
    model_metrics = summarize_model_metrics(fold_metrics)
    horizon_metrics = summarize_horizon_metrics(forecasts)

    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    forecasts.to_csv(output_dir / "forecasts.csv", index=False)
    residuals.to_csv(output_dir / "residuals.csv", index=False)
    model_metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    horizon_metrics.to_csv(output_dir / "horizon_metrics.csv", index=False)

    plot_model_metric_comparison(model_metrics, output_dir / "model_metric_comparison.png")
    plot_forecast_sample(forecasts, output_dir / "forecast_vs_actual_sample.png")
    plot_horizon_error_profile(horizon_metrics, output_dir / "horizon_error_profile.png")
    plot_error_distribution(forecasts, output_dir / "error_distribution.png")
    plot_calibration_summary(model_metrics, output_dir / "calibration_coverage.png")
    plot_quantile_metric_comparison(model_metrics, output_dir / "quantile_metrics.png")
    plot_scenario_fan_pages(forecasts, model_metrics, output_dir / "scenario_fan.png")
    write_markdown_summary(config, output_dir, model_metrics, fold_metrics)

    print("\nSummary")
    print("=" * 60)
    print(format_model_table(model_metrics))
    print(f"\nWrote artifacts to: {output_dir}")


def parse_args() -> ForecastEvaluationConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--models",
        default="seasonal_naive,xgboost,perfect",
        help=MODEL_HELP,
    )
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument("--evaluation-days", type=int, default=14)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--step-hours", type=int, default=24)
    parser.add_argument("--n-scenarios", type=int, default=200)
    parser.add_argument("--min-calibration-folds", type=int, default=3)
    parser.add_argument(
        "--calibration-days",
        type=int,
        default=90,
        help="Recent training-window days eligible for rolling-origin residual calibration.",
    )
    parser.add_argument(
        "--calibration-min-train-days",
        type=int,
        default=30,
        help="Minimum train history required before an internal calibration origin.",
    )
    parser.add_argument(
        "--calibration-step-hours",
        type=int,
        default=24,
        help="Spacing between internal rolling-origin calibration forecasts.",
    )
    parser.add_argument(
        "--max-calibration-origins",
        type=int,
        default=5,
        help="Maximum recent internal calibration origins per fold/model. Use 0 for all.",
    )
    parser.add_argument("--center-residuals", action="store_true")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    if args.calibration_days <= 0:
        parser.error("--calibration-days must be positive")
    if args.calibration_min_train_days <= 0:
        parser.error("--calibration-min-train-days must be positive")
    if args.calibration_step_hours <= 0:
        parser.error("--calibration-step-hours must be positive")
    if args.max_calibration_origins < 0:
        parser.error("--max-calibration-origins must be non-negative")

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    max_calibration_origins = args.max_calibration_origins if args.max_calibration_origins > 0 else None
    return ForecastEvaluationConfig(
        data_path=args.data_path,
        output_root=args.output_root,
        models=models,
        train_days=args.train_days,
        evaluation_days=args.evaluation_days,
        horizon_hours=args.horizon_hours,
        step_hours=args.step_hours,
        n_scenarios=args.n_scenarios,
        min_calibration_folds=args.min_calibration_folds,
        calibration_days=args.calibration_days,
        calibration_min_train_days=args.calibration_min_train_days,
        calibration_step_hours=args.calibration_step_hours,
        max_calibration_origins=max_calibration_origins,
        center_residuals=args.center_residuals,
        random_seed=args.random_seed,
    )


def run_forecast_evaluation(
    data: pl.DataFrame,
    config: ForecastEvaluationConfig,
) -> tuple[list[dict], list[dict], list[dict]]:
    train_hours = config.train_days * 24
    evaluation_hours = config.evaluation_days * 24
    min_required = train_hours + config.horizon_hours
    if len(data) < min_required:
        raise ValueError(f"Need at least {min_required} rows, got {len(data)}")

    evaluation_start = max(train_hours, len(data) - evaluation_hours)
    fold_starts = range(evaluation_start, len(data) - config.horizon_hours + 1, config.step_hours)

    fold_rows: list[dict] = []
    forecast_rows: list[dict] = []
    residual_rows: list[dict] = []

    for fold_id, test_start in enumerate(fold_starts, start=1):
        train_start = test_start - train_hours
        train_df = data.slice(train_start, train_hours)
        actual_df = data.slice(test_start, config.horizon_hours)
        fold_start_ds = actual_df["ds"][0]
        origin_ds = train_df["ds"].max()

        print(f"\nFold {fold_id}: forecast starts {fold_start_ds}")

        for model_position, requested_model_key in enumerate(config.models):
            model_key = requested_model_key.lower()
            model_label = model_key
            fit_time_s = 0.0
            predict_time_s = 0.0

            try:
                forecast_run = fit_and_predict_model(model_key, train_df, actual_df, config.horizon_hours)
                model_key = forecast_run.model_key
                model_label = forecast_run.model_name
                result = forecast_run.result
                fit_time_s = forecast_run.fit_time_s
                predict_time_s = forecast_run.predict_time_s

                actual = actual_df["price"].to_numpy()
                predicted = result.get_point_forecast().to_numpy()
                metrics = compute_all_metrics(actual, predicted)

                if model_key == "perfect":
                    calibration_df = pl.DataFrame()
                    probabilistic = evaluate_degenerate_forecast(actual=actual, predicted=predicted)
                else:
                    try:
                        calibration_df = collect_training_window_calibration_residuals(
                            model_key=model_key,
                            train_df=train_df,
                            config=config,
                        )
                    except Exception as calibration_exc:
                        calibration_df = pl.DataFrame()
                        print(f"    calibration skipped ({type(calibration_exc).__name__}: {calibration_exc})")
                    append_calibration_residual_rows(
                        residual_rows=residual_rows,
                        calibration_df=calibration_df,
                        fold_id=fold_id,
                        fold_start_ds=fold_start_ds,
                        model_key=model_key,
                    )
                    seed = config.random_seed + fold_id * 1000 + model_position
                    has_quantiles = _parse_quantile_columns(result) is not None
                    if has_quantiles:
                        probabilistic = evaluate_quantile_forecast(
                            actual=actual,
                            forecast_result=result,
                            calibration_df=calibration_df,
                            config=config,
                            seed=seed,
                        )
                    else:
                        probabilistic = evaluate_with_residual_bootstrap(
                            actual=actual,
                            forecast_result=result,
                            calibration_df=calibration_df,
                            config=config,
                            seed=seed,
                        )

                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": model_label,
                    "status": "ok",
                    "fit_time_s": fit_time_s,
                    "predict_time_s": predict_time_s,
                    "error": "",
                    **metrics,
                    **probabilistic["metrics"],
                    **empty_quantile_metrics_defaults(probabilistic["metrics"]),
                })

                append_forecast_and_residual_rows(
                    forecast_rows=forecast_rows,
                    residual_rows=residual_rows,
                    fold_id=fold_id,
                    fold_start_ds=fold_start_ds,
                    origin_ds=origin_ds,
                    model_key=model_key,
                    model_label=model_label,
                    actual_df=actual_df,
                    predicted=predicted,
                    scenario_bands=probabilistic["bands"],
                )
                prob_m = probabilistic["metrics"]
                crps_display = prob_m.get("crps", np.nan)
                pb_display = prob_m.get("mean_pinball_loss", np.nan)
                extra = f"PB={pb_display:.2f}" if not np.isnan(pb_display) else f"CRPS={crps_display:.2f}" if not np.isnan(crps_display) else "no-prob"
                print(
                    f"  {model_label}: "
                    f"WAPE={metrics['wape']:.2f}%, "
                    f"MAE={metrics['mae']:.2f}, "
                    f"{extra}, "
                    f"calib={prob_m['n_calibration_paths']}"
                )

            except Exception as exc:
                fold_rows.append({
                    "fold_id": fold_id,
                    "fold_start": fold_start_ds,
                    "model_key": model_key,
                    "model_name": model_label,
                    "status": "failed",
                    "fit_time_s": fit_time_s,
                    "predict_time_s": predict_time_s,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wape": np.nan,
                    "bias": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "pinball_loss_p50": np.nan,
                    **empty_probabilistic_metrics(),
                    **_all_quantile_metric_defaults(),
                })
                print(f"  {model_key}: FAILED ({type(exc).__name__}: {exc})")

    return fold_rows, forecast_rows, residual_rows


def collect_training_window_calibration_residuals(
    model_key: str,
    train_df: pl.DataFrame,
    config: ForecastEvaluationConfig,
) -> pl.DataFrame:
    """Build calibration residual paths using only data inside the current training window."""
    origin_starts = recent_calibration_origin_starts(len(train_df), config)
    if not origin_starts:
        return pl.DataFrame()

    initial_train_size = origin_starts[0]
    max_origins = len(origin_starts)

    def forecaster_factory():
        return make_model(model_key, config.horizon_hours)

    if model_key.startswith("xgboost"):
        with contextlib.redirect_stdout(io.StringIO()):
            return collect_rolling_origin_residuals(
                forecaster_factory,
                train_df,
                initial_train_size=initial_train_size,
                horizon=config.horizon_hours,
                step_size=config.calibration_step_hours,
                max_origins=max_origins,
                quantity_name="price",
            )

    return collect_rolling_origin_residuals(
        forecaster_factory,
        train_df,
        initial_train_size=initial_train_size,
        horizon=config.horizon_hours,
        step_size=config.calibration_step_hours,
        max_origins=max_origins,
        quantity_name="price",
    )


def recent_calibration_origin_starts(train_size: int, config: ForecastEvaluationConfig) -> list[int]:
    min_train_size = config.calibration_min_train_days * 24
    latest_origin_start = train_size - config.horizon_hours
    earliest_origin_start = max(min_train_size, train_size - config.calibration_days * 24)

    if latest_origin_start < earliest_origin_start:
        return []

    starts = list(range(earliest_origin_start, latest_origin_start + 1, config.calibration_step_hours))
    if config.max_calibration_origins is None:
        return starts
    return starts[-config.max_calibration_origins :]


def _parse_quantile_columns(forecast_result: ForecastResult) -> tuple[list[float], list[str]] | None:
    """Return (quantile_levels, column_names) for quantile columns or None."""
    prefix = f"{forecast_result.quantity_name}_q"
    cols = [c for c in forecast_result.forecast_df.columns if c.startswith(prefix)]
    if not cols:
        return None
    parsed = []
    for c in cols:
        try:
            parsed.append((int(c[len(prefix):]) / 100.0, c))
        except ValueError:
            continue
    if not parsed:
        return None
    parsed.sort()
    return [p[0] for p in parsed], [p[1] for p in parsed]


def evaluate_quantile_forecast(
    actual: np.ndarray,
    forecast_result: ForecastResult,
    calibration_df: pl.DataFrame,
    config: ForecastEvaluationConfig,
    seed: int,
) -> dict[str, dict]:
    """Evaluate a quantile-capable forecast with pinball, WIS, and quantile-based scenarios."""
    parsed = _parse_quantile_columns(forecast_result)
    if parsed is None:
        return {"metrics": empty_probabilistic_metrics(), "bands": empty_scenario_bands(actual), "horizon_quantile": {}}

    quantile_levels, quantile_cols = parsed
    q_arr = np.array(quantile_levels)
    df = forecast_result.forecast_df

    # shape: (n_quantiles, horizon)
    q_matrix = np.vstack([df[c].to_numpy().astype(np.float64) for c in quantile_cols])

    # Pinball loss and calibration over this single fold (n_obs=1 fold)
    actual_2d = actual[None, :]            # (1, horizon)
    q_3d = q_matrix[:, None, :]           # (n_q, 1, horizon)
    pb_by_horizon = pinball_loss_by_horizon(actual_2d, q_3d, q_arr)   # (n_q, horizon)
    cal_by_horizon = quantile_calibration_by_horizon(actual_2d, q_3d, q_arr)

    # WIS using symmetric central intervals (pair q_low with q_high)
    median_col = quantile_cols[int(np.argmin([abs(q - 0.50) for q in quantile_levels]))]
    median_pred = df[median_col].to_numpy().astype(np.float64)
    lower_bounds_list: list[np.ndarray] = []
    upper_bounds_list: list[np.ndarray] = []
    alphas_list: list[float] = []
    for i, q_low in enumerate(quantile_levels):
        q_high = 1.0 - q_low
        j_matches = [j for j, q in enumerate(quantile_levels) if abs(q - q_high) < 1e-6]
        if q_low < 0.5 and j_matches:
            j = j_matches[0]
            lower_bounds_list.append(df[quantile_cols[i]].to_numpy().astype(np.float64))
            upper_bounds_list.append(df[quantile_cols[j]].to_numpy().astype(np.float64))
            alphas_list.append(2 * q_low)

    wis_value = np.nan
    if lower_bounds_list:
        wis_value = weighted_interval_score(
            actual,
            median_pred,
            np.vstack(lower_bounds_list),
            np.vstack(upper_bounds_list),
            np.array(alphas_list),
        )

    # Interval-level 90% coverage: use q05/q95 if available
    q05_matches = [j for j, q in enumerate(quantile_levels) if abs(q - 0.05) < 1e-6]
    q95_matches = [j for j, q in enumerate(quantile_levels) if abs(q - 0.95) < 1e-6]
    if q05_matches and q95_matches:
        lower_90 = df[quantile_cols[q05_matches[0]]].to_numpy().astype(np.float64)
        upper_90 = df[quantile_cols[q95_matches[0]]].to_numpy().astype(np.float64)
    else:
        lower_90 = np.full_like(actual, np.nan, dtype=float)
        upper_90 = np.full_like(actual, np.nan, dtype=float)

    coverage_90 = coverage_probability(actual, lower_90, upper_90) if not np.any(np.isnan(lower_90)) else np.nan
    coverage_err_90 = interval_coverage_error(actual, lower_90, upper_90, 0.90) if not np.any(np.isnan(lower_90)) else np.nan
    iw_90 = interval_width(lower_90, upper_90) if not np.any(np.isnan(lower_90)) else np.nan

    # Independent-uniform scenario generator (marginal diagnostic)
    n_cal_paths = count_complete_calibration_paths(calibration_df, config.horizon_hours)
    gen_indep = QuantileInterpolatedScenarioGenerator(use_empirical_copula=False)
    gen_indep.fit(calibration_df if not calibration_df.is_empty() else pl.DataFrame())
    opt_indep = gen_indep.generate(forecast_result, ScenarioGenerationConfig(n_scenarios=config.n_scenarios, random_seed=seed))
    samples_indep = np.vstack([t.prices for t in opt_indep.trajectories])
    crps_indep = crps_ensemble(actual, samples_indep)
    es_indep = energy_score(actual.reshape(1, -1), samples_indep[:, None, :])

    # Empirical-copula scenario generator
    gen_copula = QuantileInterpolatedScenarioGenerator(use_empirical_copula=True)
    gen_copula.fit(calibration_df if not calibration_df.is_empty() else pl.DataFrame())
    opt_copula = gen_copula.generate(
        forecast_result,
        ScenarioGenerationConfig(n_scenarios=config.n_scenarios, random_seed=seed, match_model_name=True),
    )
    samples_copula = np.vstack([t.prices for t in opt_copula.trajectories])
    crps_copula = crps_ensemble(actual, samples_copula)
    es_copula = energy_score(actual.reshape(1, -1), samples_copula[:, None, :])

    # Bootstrap-based CRPS for comparison if calibration data available
    crps_bootstrap = np.nan
    es_bootstrap = np.nan
    if n_cal_paths >= config.min_calibration_folds:
        bootstrap_result = evaluate_with_residual_bootstrap(actual, forecast_result, calibration_df, config, seed)
        crps_bootstrap = bootstrap_result["metrics"]["crps"]
        es_bootstrap = bootstrap_result["metrics"]["energy_score"]

    metrics = {
        "n_calibration_paths": n_cal_paths,
        "n_scenarios": config.n_scenarios,
        # Residual bootstrap baseline (nan if insufficient calibration)
        "crps": crps_bootstrap,
        "energy_score": es_bootstrap,
        "coverage_90": coverage_90,
        "coverage_error_90": coverage_err_90,
        "interval_width_90": iw_90,
        # Quantile-specific metrics
        "mean_pinball_loss": mean_pinball_loss(actual_2d, q_3d, q_arr),
        "mean_calibration_error": mean_calibration_error(actual_2d, q_3d, q_arr),
        "wis": wis_value,
        # Quantile-scenario generators
        "crps_indep_uniform": crps_indep,
        "energy_score_indep_uniform": es_indep,
        "crps_empirical_copula": crps_copula,
        "energy_score_empirical_copula": es_copula,
    }

    bands_samples = samples_copula  # use copula scenarios for fan plots
    lower_fan = np.quantile(bands_samples, 0.05, axis=0)
    upper_fan = np.quantile(bands_samples, 0.95, axis=0)
    bands = {
        "scenario_mean": np.mean(bands_samples, axis=0),
        "scenario_p05": lower_fan,
        "scenario_p25": np.quantile(bands_samples, 0.25, axis=0),
        "scenario_p75": np.quantile(bands_samples, 0.75, axis=0),
        "scenario_p95": upper_fan,
    }

    # Per-horizon quantile data for downstream analysis
    horizon_quantile = {
        "quantile_levels": quantile_levels,
        "pinball_by_horizon": pb_by_horizon.tolist(),
        "calibration_by_horizon": cal_by_horizon.tolist(),
    }

    return {"metrics": metrics, "bands": bands, "horizon_quantile": horizon_quantile}


def evaluate_with_residual_bootstrap(
    actual: np.ndarray,
    forecast_result: ForecastResult,
    calibration_df: pl.DataFrame,
    config: ForecastEvaluationConfig,
    seed: int,
) -> dict[str, dict]:
    calibration_paths = count_complete_calibration_paths(calibration_df, config.horizon_hours)
    if calibration_paths < config.min_calibration_folds:
        return {"metrics": empty_probabilistic_metrics(calibration_paths), "bands": empty_scenario_bands(actual)}

    generator = ResidualBlockBootstrapScenarioGenerator()
    generator.fit(calibration_df)
    optimization_input = generator.generate(
        forecast_result,
        ScenarioGenerationConfig(
            n_scenarios=config.n_scenarios,
            random_seed=seed,
            center_residuals=config.center_residuals,
            match_model_name=True,
        ),
    )
    samples = np.vstack([trajectory.prices for trajectory in optimization_input.trajectories])
    lower_90 = np.quantile(samples, CENTRAL_INTERVAL_ALPHA / 2, axis=0)
    upper_90 = np.quantile(samples, 1 - CENTRAL_INTERVAL_ALPHA / 2, axis=0)

    metrics = {
        "n_calibration_paths": calibration_paths,
        "n_scenarios": config.n_scenarios,
        "crps": crps_ensemble(actual, samples),
        "energy_score": energy_score(actual.reshape(1, -1), samples[:, None, :]),
        "coverage_90": coverage_probability(actual, lower_90, upper_90),
        "coverage_error_90": interval_coverage_error(actual, lower_90, upper_90, 1 - CENTRAL_INTERVAL_ALPHA),
        "interval_width_90": interval_width(lower_90, upper_90),
    }
    bands = {
        "scenario_mean": np.mean(samples, axis=0),
        "scenario_p05": lower_90,
        "scenario_p25": np.quantile(samples, 0.25, axis=0),
        "scenario_p75": np.quantile(samples, 0.75, axis=0),
        "scenario_p95": upper_90,
    }
    return {"metrics": metrics, "bands": bands}


def evaluate_degenerate_forecast(actual: np.ndarray, predicted: np.ndarray) -> dict[str, dict]:
    samples = predicted.reshape(1, -1)
    metrics = {
        "n_calibration_paths": 0,
        "n_scenarios": 1,
        "crps": crps_ensemble(actual, samples),
        "energy_score": energy_score(actual.reshape(1, -1), samples[:, None, :]),
        "coverage_90": coverage_probability(actual, predicted, predicted),
        "coverage_error_90": interval_coverage_error(actual, predicted, predicted, 1 - CENTRAL_INTERVAL_ALPHA),
        "interval_width_90": interval_width(predicted, predicted),
    }
    bands = {
        "scenario_mean": predicted,
        "scenario_p05": predicted,
        "scenario_p25": predicted,
        "scenario_p75": predicted,
        "scenario_p95": predicted,
    }
    return {"metrics": metrics, "bands": bands}


def _all_quantile_metric_defaults() -> dict:
    return {
        "mean_pinball_loss": np.nan,
        "mean_calibration_error": np.nan,
        "wis": np.nan,
        "crps_indep_uniform": np.nan,
        "energy_score_indep_uniform": np.nan,
        "crps_empirical_copula": np.nan,
        "energy_score_empirical_copula": np.nan,
    }


def empty_quantile_metrics_defaults(probabilistic_metrics: dict) -> dict:
    """Fill in default nan values for quantile metrics that are absent in non-quantile models."""
    quantile_keys = _all_quantile_metric_defaults().keys()
    return {k: probabilistic_metrics.get(k, np.nan) for k in quantile_keys}


def empty_probabilistic_metrics(n_calibration_paths: int = 0) -> dict:
    return {
        "n_calibration_paths": n_calibration_paths,
        "n_scenarios": 0,
        "crps": np.nan,
        "energy_score": np.nan,
        "coverage_90": np.nan,
        "coverage_error_90": np.nan,
        "interval_width_90": np.nan,
    }


def empty_scenario_bands(actual: np.ndarray) -> dict:
    empty = np.full_like(actual, np.nan, dtype=float)
    return {
        "scenario_mean": empty,
        "scenario_p05": empty,
        "scenario_p25": empty,
        "scenario_p75": empty,
        "scenario_p95": empty,
    }


def count_complete_calibration_paths(calibration_df: pl.DataFrame, horizon: int) -> int:
    if (
        calibration_df.is_empty()
        or "origin_ds" not in calibration_df.columns
        or "horizon" not in calibration_df.columns
    ):
        return 0
    counts = (
        calibration_df
        .filter(pl.col("horizon") <= horizon)
        .group_by("origin_ds")
        .agg(pl.col("horizon").n_unique().alias("n_horizons"))
    )
    return int(counts.filter(pl.col("n_horizons") == horizon).height)


def append_calibration_residual_rows(
    residual_rows: list[dict],
    calibration_df: pl.DataFrame,
    fold_id: int,
    fold_start_ds,
    model_key: str,
) -> None:
    if calibration_df.is_empty():
        return

    residual_rows.extend(
        {
            **row,
            "source": "training_calibration",
            "model_key": model_key,
            "fold_id": fold_id,
            "fold_start": fold_start_ds,
        }
        for row in calibration_df.iter_rows(named=True)
    )


def append_forecast_and_residual_rows(
    forecast_rows: list[dict],
    residual_rows: list[dict],
    fold_id: int,
    fold_start_ds,
    origin_ds,
    model_key: str,
    model_label: str,
    actual_df: pl.DataFrame,
    predicted: np.ndarray,
    scenario_bands: dict[str, np.ndarray],
) -> None:
    actual_values = actual_df["price"].to_numpy()
    timestamps = actual_df["ds"].to_list()
    for horizon_idx, (ds, actual, pred) in enumerate(zip(timestamps, actual_values, predicted, strict=True), start=1):
        residual = float(actual - pred)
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
            "abs_error": abs(pred - actual),
            "squared_error": (pred - actual) ** 2,
            "scenario_mean": scenario_bands["scenario_mean"][horizon_idx - 1],
            "scenario_p05": scenario_bands["scenario_p05"][horizon_idx - 1],
            "scenario_p25": scenario_bands["scenario_p25"][horizon_idx - 1],
            "scenario_p75": scenario_bands["scenario_p75"][horizon_idx - 1],
            "scenario_p95": scenario_bands["scenario_p95"][horizon_idx - 1],
        })

        residual_row = {
            "origin_ds": origin_ds,
            "target_ds": ds,
            "horizon": horizon_idx,
            "actual": float(actual),
            "prediction": float(pred),
            "residual": residual,
            "model_name": model_label,
            "quantity_name": "price",
        }
        residual_rows.append({
            **residual_row,
            "source": "evaluation",
            "model_key": model_key,
            "fold_id": fold_id,
            "fold_start": fold_start_ds,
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
            mean_wape=("wape", "mean"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_bias=("bias", "mean"),
            mean_crps=("crps", "mean"),
            mean_energy_score=("energy_score", "mean"),
            mean_coverage_90=("coverage_90", "mean"),
            mean_coverage_error_90=("coverage_error_90", "mean"),
            mean_interval_width_90=("interval_width_90", "mean"),
            mean_pinball_loss=("mean_pinball_loss", "mean"),
            mean_calibration_error=("mean_calibration_error", "mean"),
            mean_wis=("wis", "mean"),
            mean_crps_indep_uniform=("crps_indep_uniform", "mean"),
            mean_energy_score_indep_uniform=("energy_score_indep_uniform", "mean"),
            mean_crps_empirical_copula=("crps_empirical_copula", "mean"),
            mean_energy_score_empirical_copula=("energy_score_empirical_copula", "mean"),
            avg_fit_time_s=("fit_time_s", "mean"),
            avg_predict_time_s=("predict_time_s", "mean"),
        )
        .merge(failures.reset_index(), on="model_key", how="left")
        .sort_values(["mean_wape", "mean_rmse"], ascending=True)
    )

    baseline = summary.loc[summary["model_key"] == "seasonal_naive", "mean_wape"]
    baseline_wape = float(baseline.iloc[0]) if not baseline.empty else np.nan
    summary["wape_vs_seasonal_naive"] = summary["mean_wape"] - baseline_wape
    return summary


def summarize_horizon_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    if forecasts.empty:
        return pd.DataFrame()

    return (
        forecasts
        .groupby(["model_key", "model_name", "horizon_hour"], as_index=False)
        .agg(
            mean_actual_price=("actual_price", "mean"),
            mean_predicted_price=("predicted_price", "mean"),
            mean_error=("error", "mean"),
            mae=("abs_error", "mean"),
            rmse=("squared_error", lambda values: float(np.sqrt(np.mean(values)))),
        )
        .sort_values(["model_key", "horizon_hour"])
    )


def plot_model_metric_comparison(model_metrics: pd.DataFrame, output_path: Path) -> None:
    if model_metrics.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_metric_bar(axes[0, 0], model_metrics, "mean_wape", "Mean WAPE", "%", ascending=False)
    plot_metric_bar(axes[0, 1], model_metrics, "mean_rmse", "Mean RMSE", "EUR/MWh", ascending=False)
    plot_metric_bar(axes[1, 0], model_metrics, "mean_crps", "Mean CRPS", "EUR/MWh", ascending=False)
    plot_metric_bar(axes[1, 1], model_metrics, "mean_energy_score", "Mean Energy Score", "EUR/MWh", ascending=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bar(
    ax: plt.Axes,
    model_metrics: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    ascending: bool,
) -> None:
    data = model_metrics.dropna(subset=[column]).sort_values(column, ascending=ascending)
    if data.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_axis_off()
        return
    ax.barh(data["model_key"], data[column])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)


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


def plot_horizon_error_profile(horizon_metrics: pd.DataFrame, output_path: Path) -> None:
    if horizon_metrics.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_key, group in horizon_metrics.groupby("model_key"):
        ordered = group.sort_values("horizon_hour")
        axes[0].plot(ordered["horizon_hour"], ordered["mae"], marker="o", label=model_key)
        axes[1].plot(ordered["horizon_hour"], ordered["mean_error"], marker="o", label=model_key)

    axes[0].set_title("MAE by Forecast Horizon")
    axes[0].set_xlabel("Horizon hour")
    axes[0].set_ylabel("MAE (EUR/MWh)")
    axes[0].grid(alpha=0.3)

    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("Bias by Forecast Horizon")
    axes[1].set_xlabel("Horizon hour")
    axes[1].set_ylabel("Mean forecast error (EUR/MWh)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(forecasts: pd.DataFrame, output_path: Path) -> None:
    if forecasts.empty:
        return

    model_keys = list(forecasts["model_key"].drop_duplicates())
    errors = [
        forecasts.loc[forecasts["model_key"] == model_key, "error"].dropna().to_numpy() for model_key in model_keys
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(errors, tick_labels=model_keys, showfliers=False)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("Forecast Error Distribution")
    ax.set_ylabel("Predicted - actual (EUR/MWh)")
    ax.grid(axis="y", alpha=0.3)
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_summary(model_metrics: pd.DataFrame, output_path: Path) -> None:
    if model_metrics.empty or model_metrics["mean_coverage_90"].dropna().empty:
        return

    data = model_metrics.dropna(subset=["mean_coverage_90"]).sort_values("mean_coverage_90")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(data["model_key"], data["mean_coverage_90"])
    ax.axvline(0.90, color="black", linestyle="--", linewidth=1.3, label="nominal 90%")
    ax.set_xlim(0, 1)
    ax.set_title("Residual-Bootstrap 90% Interval Coverage")
    ax.set_xlabel("Empirical coverage")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_quantile_metric_comparison(model_metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot pinball loss, WIS, CRPS-Copula, and ES-Copula for quantile-capable models."""
    if model_metrics.empty:
        return

    quantile_rows = model_metrics.dropna(subset=["mean_pinball_loss"])
    if quantile_rows.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_metric_bar(axes[0, 0], quantile_rows, "mean_pinball_loss", "Mean Pinball Loss", "EUR/MWh", ascending=False)
    plot_metric_bar(axes[0, 1], quantile_rows, "mean_wis", "Mean WIS", "EUR/MWh", ascending=False)
    plot_metric_bar(axes[1, 0], quantile_rows, "mean_crps_empirical_copula", "CRPS (empirical copula)", "EUR/MWh", ascending=False)
    plot_metric_bar(axes[1, 1], quantile_rows, "mean_energy_score_empirical_copula", "Energy Score (empirical copula)", "EUR/MWh", ascending=False)
    fig.suptitle("Quantile Model Metrics")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_fan_pages(forecasts: pd.DataFrame, model_metrics: pd.DataFrame, output_path: Path) -> None:
    if forecasts.empty or model_metrics.empty:
        return

    ranked = model_metrics[model_metrics["model_key"] != "perfect"].sort_values("mean_crps", na_position="last")
    if ranked.empty:
        ranked = model_metrics.sort_values("mean_crps", na_position="last")
    model_key = ranked.iloc[0]["model_key"]

    model_forecasts = forecasts[forecasts["model_key"] == model_key].copy()
    if model_forecasts.empty:
        return

    fold_ids = sorted(model_forecasts["fold_id"].unique())
    rows_per_page = 5
    for page_start in range(0, len(fold_ids), rows_per_page):
        page_fold_ids = fold_ids[page_start : page_start + rows_per_page]
        fig, axes = plt.subplots(
            len(page_fold_ids),
            1,
            figsize=(13, 2.7 * len(page_fold_ids)),
            sharex=False,
            sharey=True,
            squeeze=False,
        )
        page_forecasts = model_forecasts[model_forecasts["fold_id"].isin(page_fold_ids)]
        y_min, y_max = _scenario_fan_y_limits(page_forecasts)

        for row_idx, fold_id in enumerate(page_fold_ids):
            ax = axes[row_idx, 0]
            fold = model_forecasts[model_forecasts["fold_id"] == fold_id].sort_values("ds").copy()
            fold["ds"] = pd.to_datetime(fold["ds"])
            x_values = np.arange(len(fold))

            has_fan = fold["scenario_p05"].notna().any()
            if has_fan:
                ax.fill_between(x_values, fold["scenario_p05"], fold["scenario_p95"], alpha=0.18, label="p05-p95")
                ax.fill_between(x_values, fold["scenario_p25"], fold["scenario_p75"], alpha=0.28, label="p25-p75")
            else:
                ax.text(
                    0.01,
                    0.88,
                    "insufficient calibration",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="dimgray",
                )
            ax.plot(x_values, fold["actual_price"], color="black", linewidth=1.8, label="actual")
            ax.plot(x_values, fold["predicted_price"], color="tab:blue", linewidth=1.4, marker="o", label="point")

            tick_step = max(1, len(x_values) // 8)
            ax.set_xticks(x_values[::tick_step])
            ax.set_xticklabels([ts.strftime("%m-%d %H:%M") for ts in fold["ds"].iloc[::tick_step]], rotation=20)
            ax.set_title(f"Fold {fold_id}: {fold['ds'].iloc[0].strftime('%Y-%m-%d %H:%M')}")
            ax.set_ylabel("EUR/MWh")
            ax.set_ylim(y_min, y_max)
            ax.grid(alpha=0.3)
            if row_idx == 0:
                ax.legend(loc="upper left", ncols=4, fontsize=8)

        first_fold = page_fold_ids[0]
        last_fold = page_fold_ids[-1]
        fig.suptitle(f"Residual-Bootstrap Scenario Fan ({model_key}, folds {first_fold}-{last_fold})")
        axes[-1, 0].set_xlabel("Timestamp")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(_scenario_fan_page_path(output_path, first_fold, last_fold), dpi=160, bbox_inches="tight")
        plt.close(fig)


def _scenario_fan_page_path(output_path: Path, first_fold: int, last_fold: int) -> Path:
    return output_path.with_name(f"{output_path.stem}_folds_{first_fold:03d}_{last_fold:03d}{output_path.suffix}")


def _scenario_fan_y_limits(page_forecasts: pd.DataFrame) -> tuple[float, float]:
    columns = ["actual_price", "predicted_price", "scenario_p05", "scenario_p95"]
    values = page_forecasts[columns].to_numpy(dtype=float).ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0

    y_min = float(np.min(finite))
    y_max = float(np.max(finite))
    padding = max(abs(y_min) * 0.05, 1.0) if y_min == y_max else (y_max - y_min) * 0.08
    return y_min - padding, y_max + padding


def write_markdown_summary(
    config: ForecastEvaluationConfig,
    output_dir: Path,
    model_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> None:
    lines = [
        "# Forecast Evaluation Summary",
        "",
        f"- Data: `{config.data_path}`",
        f"- Models: `{', '.join(config.models)}`",
        f"- Train window: {config.train_days} days",
        f"- Evaluation window: {config.evaluation_days} days",
        f"- Horizon: {config.horizon_hours} hours",
        f"- Step: {config.step_hours} hours",
        f"- Residual-bootstrap scenarios: {config.n_scenarios}",
        f"- Calibration window: last {config.calibration_days} training days",
        f"- Calibration step: {config.calibration_step_hours} hours",
        f"- Maximum calibration origins per fold/model: {config.max_calibration_origins or 'all'}",
        f"- Minimum complete calibration paths before probabilistic scoring: {config.min_calibration_folds}",
        "",
        "## Model Ranking",
        "",
        format_model_table(model_metrics),
        "",
        "## Notes",
        "",
        "- This script evaluates forecasts only; it does not run battery optimization or PnL scoring.",
        "- Probabilistic metrics use residual block bootstrap calibrated by rolling-origin forecasts inside each fold's training window.",
        "- CRPS/coverage values are blank only when the training window cannot produce enough complete calibration paths.",
        "- `PerfectForecast(oracle)` is an upper-bound benchmark, not a deployable model.",
        "- For `xgboost_multi_quantile`: Pinball, WIS, and CalErr measure quantile sharpness/calibration; CRPS-Copula/ES-Copula use empirical rank-vector sampling for path dependence.",
    ]

    failures = fold_metrics[fold_metrics["status"] != "ok"]
    if not failures.empty:
        lines.extend(["", "## Failures", ""])
        for _, row in failures.iterrows():
            lines.append(f"- Fold {row['fold_id']} `{row['model_key']}`: {row['error']}")

    (output_dir / "forecast_evaluation_summary.md").write_text("\n".join(lines) + "\n")


def format_model_table(model_metrics: pd.DataFrame) -> str:
    if model_metrics.empty:
        return "No successful model runs."

    headers = [
        "Model", "WAPE", "MAE", "RMSE",
        "CRPS", "Coverage 90",
        "Pinball", "CalErr", "WIS",
        "CRPS-Copula", "ES-Copula",
        "Fit Time", "Failures",
    ]
    rows = []
    for _, row in model_metrics.iterrows():
        rows.append([
            str(row["model_key"]),
            format_float(row["mean_wape"], "{:.2f}"),
            format_float(row["mean_mae"], "{:.2f}"),
            format_float(row["mean_rmse"], "{:.2f}"),
            format_float(row["mean_crps"], "{:.2f}"),
            format_float(row["mean_coverage_90"], "{:.2f}"),
            format_float(row.get("mean_pinball_loss", np.nan), "{:.2f}"),
            format_float(row.get("mean_calibration_error", np.nan), "{:.3f}"),
            format_float(row.get("mean_wis", np.nan), "{:.2f}"),
            format_float(row.get("mean_crps_empirical_copula", np.nan), "{:.2f}"),
            format_float(row.get("mean_energy_score_empirical_copula", np.nan), "{:.2f}"),
            format_float(row["avg_fit_time_s"], "{:.2f}"),
            str(int(row["failures"])),
        ])

    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(table)


def format_float(value: float, template: str) -> str:
    return "" if pd.isna(value) else template.format(value)


if __name__ == "__main__":
    main()
