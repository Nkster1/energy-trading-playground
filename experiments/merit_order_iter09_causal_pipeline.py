"""
Iter 9 - Deterministic causal merit-order pipeline, end to end.

POC complexity:
  - Uses saved iter-7 canonical forecasts instead of retraining.
  - 10 folds x 38h x 3 price variants.
  - No XGBoost, no quantiles, no stochastic scenarios, no MIP loop.
  - This is enough to test deterministic price synthesis + greedy PnL before Phase D.

Outputs:
  experiments/results/merit_order_iter09_causal_pipeline/{timestamp}/
"""

from __future__ import annotations

import math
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
sys.path.insert(0, str(Path(__file__).parent))

from merit_order_iter08_supply_stack_curve import (
    DISPATCHABLE_ORDER,
    LOW_COST_SUPPLY_COLS,
    assign_marginal_layers,
    calibrate_quarterly_costs,
    load_market_data as load_iter08_market_data,
)

from energy_trading.evaluation.metrics import bias, mae, rmse, wape
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.merit_order.plant_taxonomy import gen_to_cap
from energy_trading.merit_order.supply_stack import build_supply_stack, marginal_layer, synthesise_price

PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
ITER07_DIR = Path(__file__).parent / "results/merit_order_iter07_rf_upgrade/20260509_143020"
LOCKED_BASELINE_CAPTURE = 85.76
LOCKED_BASELINE_PNL_EUR = 2764.56
V1_BEST_CAPTURE = 90.76
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter09_causal_pipeline/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"

PRIMARY_MODELS = {
    "solar": "rf",
    "wind_onshore": "ridge",
    "wind_offshore": "rf",
    "demand": "rf",
}
SENSITIVITY_MODELS = {
    **PRIMARY_MODELS,
    "wind_offshore": "ridge",
}


def _clean_mw(value: object) -> float:
    if value is None:
        return 0.0
    value_float = float(value)
    if not math.isfinite(value_float):
        return 0.0
    return max(value_float, 0.0)


def _quarter_key(ts: datetime) -> str:
    quarter = (ts.month - 1) // 3 + 1
    return f"{ts.year}Q{quarter}"


def load_raw_market_data() -> pl.DataFrame:
    df = pl.read_parquet(PARQUET_PATH).rename({"timestamp": "ds"}).sort("ds")
    rolling_cols = ["demand", "gen_hydro_run_of_river", "gen_biomass", "gen_waste", "gen_other_renewable", "gen_geothermal"]
    return df.with_columns(
        [
            pl.col(col).shift(1).rolling_mean(window_size=168).alias(f"{col}_origin_rolling_7d")
            for col in rolling_cols
        ]
    )


def _target_forecast(validation_points: pl.DataFrame, target: str, model: str) -> pl.DataFrame:
    return validation_points.filter((pl.col("target") == target) & (pl.col("model") == model)).select(
        "fold",
        pl.col("test_timestamp").cast(pl.Datetime("ns", "UTC")),
        pl.col("ds").cast(pl.Datetime("ns", "UTC")),
        "horizon",
        pl.col("forecast").alias(f"{target}_forecast"),
        pl.col("actual").alias(f"{target}_actual"),
    )


def load_iter7_component_forecasts(raw: pl.DataFrame, models: dict[str, str]) -> pl.DataFrame:
    validation_points = pl.read_parquet(ITER07_DIR / "validation_points.parquet")
    solar = pl.read_csv(ITER07_DIR / f"solar_fold_tables/solar_{models['solar']}_all_folds.csv", try_parse_dates=True).select(
        "fold",
        pl.col("test_timestamp").cast(pl.Datetime("ns", "UTC")),
        pl.col("ds").cast(pl.Datetime("ns", "UTC")),
        "horizon",
        pl.col("forecast_mw").alias("gen_solar_forecast"),
        pl.col("actual_mw").alias("gen_solar_actual"),
    )
    wind_onshore = _target_forecast(validation_points, "wind_onshore", models["wind_onshore"]).rename(
        {"wind_onshore_forecast": "gen_wind_onshore_forecast", "wind_onshore_actual": "gen_wind_onshore_actual"}
    )
    wind_offshore = _target_forecast(validation_points, "wind_offshore", models["wind_offshore"]).rename(
        {"wind_offshore_forecast": "gen_wind_offshore_forecast", "wind_offshore_actual": "gen_wind_offshore_actual"}
    )
    demand = _target_forecast(validation_points, "demand", models["demand"]).rename(
        {"demand_forecast": "demand_relative_forecast", "demand_actual": "demand_relative_actual"}
    )

    joined = solar.join(wind_onshore, on=["fold", "test_timestamp", "ds", "horizon"], how="inner")
    joined = joined.join(wind_offshore, on=["fold", "test_timestamp", "ds", "horizon"], how="inner")
    joined = joined.join(demand, on=["fold", "test_timestamp", "ds", "horizon"], how="inner")

    raw_cols = [
        "ds",
        "price",
        "demand",
        "cap_solar",
        *LOW_COST_SUPPLY_COLS,
        *DISPATCHABLE_ORDER,
        *[gen_to_cap(col) for col in DISPATCHABLE_ORDER],
        "demand_origin_rolling_7d",
        "gen_hydro_run_of_river_origin_rolling_7d",
        "gen_biomass_origin_rolling_7d",
        "gen_waste_origin_rolling_7d",
        "gen_other_renewable_origin_rolling_7d",
        "gen_geothermal_origin_rolling_7d",
    ]
    out = joined.join(raw.select(raw_cols), on="ds", how="left").sort(["fold", "horizon"])

    origins = raw.select(
        pl.col("ds").alias("test_timestamp"),
        pl.col("demand_origin_rolling_7d").alias("origin_demand_rolling_7d"),
        pl.col("gen_hydro_run_of_river_origin_rolling_7d").alias("origin_hydro_ror_rolling_7d"),
        pl.col("gen_biomass_origin_rolling_7d").alias("origin_biomass_rolling_7d"),
        pl.col("gen_waste_origin_rolling_7d").alias("origin_waste_rolling_7d"),
        pl.col("gen_other_renewable_origin_rolling_7d").alias("origin_other_renewable_rolling_7d"),
        pl.col("gen_geothermal_origin_rolling_7d").alias("origin_geothermal_rolling_7d"),
    )
    out = out.join(origins, on="test_timestamp", how="left")
    return out.with_columns(
        (pl.col("demand_relative_forecast") * pl.col("origin_demand_rolling_7d")).alias("demand_forecast"),
        pl.col("gen_solar_forecast").clip(0.0, None),
        pl.col("gen_wind_onshore_forecast").clip(0.0, None),
        pl.col("gen_wind_offshore_forecast").clip(0.0, None),
    )


def cost_lookup_for_fold(test_ts: datetime, iter08_df: pl.DataFrame) -> dict[tuple[str, str], float]:
    train = iter08_df.filter(pl.col("timestamp") < test_ts)
    costs = calibrate_quarterly_costs(assign_marginal_layers(train))
    return {
        (row["quarter"], row["layer"]): float(row["marginal_cost_eur_per_mwh"])
        for row in costs.iter_rows(named=True)
    }


def _lookup_cost(costs: dict[tuple[str, str], float], quarter: str, layer: str) -> float:
    if (quarter, layer) in costs:
        return costs[(quarter, layer)]
    layer_values = [value for (_quarter, key), value in costs.items() if key == layer]
    if layer_values:
        return float(np.median(layer_values))
    fallback = {
        "renewables_surplus": 0.0,
        "gen_hydro_reservoir": 40.0,
        "gen_hydro_pumped": 110.0,
        "gen_lignite": 120.0,
        "gen_hard_coal": 145.0,
        "gen_fossil_gas": 170.0,
        "gen_coal_gas": 170.0,
        "gen_other": 170.0,
        "gen_oil": 250.0,
        "scarcity": 500.0,
    }
    return fallback[layer]


def synthesize_variant_rows(frame: pl.DataFrame, iter08_df: pl.DataFrame, variant: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for fold in sorted(frame["fold"].unique().to_list()):
        fold_df = frame.filter(pl.col("fold") == fold).sort("horizon")
        test_ts = fold_df["test_timestamp"][0]
        costs = cost_lookup_for_fold(test_ts, iter08_df)

        for row in fold_df.iter_rows(named=True):
            quarter = _quarter_key(row["ds"])
            if variant == "perfect_input":
                demand_mw = _clean_mw(row["demand"])
                renewable_supply = {col: _clean_mw(row[col]) for col in LOW_COST_SUPPLY_COLS}
            else:
                demand_mw = _clean_mw(row["demand_forecast"])
                renewable_supply = {
                    "gen_solar": _clean_mw(row["gen_solar_forecast"]),
                    "gen_wind_onshore": _clean_mw(row["gen_wind_onshore_forecast"]),
                    "gen_wind_offshore": _clean_mw(row["gen_wind_offshore_forecast"]),
                    "gen_hydro_run_of_river": _clean_mw(row["origin_hydro_ror_rolling_7d"]),
                    "gen_biomass": _clean_mw(row["origin_biomass_rolling_7d"]),
                    "gen_waste": _clean_mw(row["origin_waste_rolling_7d"]),
                    "gen_other_renewable": _clean_mw(row["origin_other_renewable_rolling_7d"]),
                    "gen_geothermal": _clean_mw(row["origin_geothermal_rolling_7d"]),
                    "gen_nuclear": 0.0,
                }

            dispatchable_capacity = {
                col: max(_clean_mw(row[gen_to_cap(col)]), _clean_mw(row[col]))
                for col in DISPATCHABLE_ORDER
            }
            plant_costs = {col: _lookup_cost(costs, quarter, col) for col in DISPATCHABLE_ORDER}
            stack = build_supply_stack(
                timestamp=row["ds"],
                renewable_supply_mw=renewable_supply,
                dispatchable_capacity_mw=dispatchable_capacity,
                plant_marginal_costs=plant_costs,
                dispatchable_order=DISPATCHABLE_ORDER,
                renewable_marginal_cost_eur_per_mwh=_lookup_cost(costs, quarter, "renewables_surplus"),
            )
            predicted_price = synthesise_price(
                stack,
                demand_mw,
                scarcity_price_eur_per_mwh=_lookup_cost(costs, quarter, "scarcity"),
            )
            residual_demand = demand_mw - sum(renewable_supply.values())
            rows.append(
                {
                    "variant": variant,
                    "fold": int(row["fold"]),
                    "test_timestamp": row["test_timestamp"],
                    "horizon": int(row["horizon"]),
                    "ds": row["ds"],
                    "actual_price": float(row["price"]),
                    "predicted_price": predicted_price,
                    "residual": predicted_price - float(row["price"]),
                    "demand_mw": demand_mw,
                    "low_cost_supply_mw": sum(renewable_supply.values()),
                    "residual_demand_mw": residual_demand,
                    "marginal_layer": marginal_layer(stack, demand_mw),
                }
            )
    return rows


def metrics_by_variant(results: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    overall_rows = []
    fold_rows = []
    for variant in sorted(results["variant"].unique().to_list()):
        sub = results.filter(pl.col("variant") == variant)
        actual = sub["actual_price"].to_numpy()
        pred = sub["predicted_price"].to_numpy()
        total_pnl = 0.0
        total_oracle_pnl = 0.0
        for fold in sorted(sub["fold"].unique().to_list()):
            f = sub.filter(pl.col("fold") == fold).sort("horizon")
            fold_actual = f["actual_price"].to_numpy()
            fold_pred = f["predicted_price"].to_numpy()
            fold_pnl = simulated_trading_pnl(fold_actual, fold_pred)
            fold_oracle = simulated_trading_pnl(fold_actual, fold_actual)
            total_pnl += fold_pnl
            total_oracle_pnl += fold_oracle
            fold_rows.append(
                {
                    "variant": variant,
                    "fold": int(fold),
                    "test_timestamp": f["test_timestamp"][0],
                    "wape": wape(fold_actual, fold_pred),
                    "bias": bias(fold_actual, fold_pred),
                    "mae": mae(fold_actual, fold_pred),
                    "rmse": rmse(fold_actual, fold_pred),
                    "pnl_eur": fold_pnl,
                    "oracle_pnl_eur": fold_oracle,
                    "pnl_capture": fold_pnl / fold_oracle * 100 if fold_oracle else np.nan,
                }
            )
        overall_rows.append(
            {
                "variant": variant,
                "n_points": len(sub),
                "wape": wape(actual, pred),
                "bias": bias(actual, pred),
                "mae": mae(actual, pred),
                "rmse": rmse(actual, pred),
                "total_pnl_eur": total_pnl,
                "total_oracle_pnl_eur": total_oracle_pnl,
                "pnl_capture": total_pnl / total_oracle_pnl * 100 if total_oracle_pnl else np.nan,
                "delta_vs_locked_capture": total_pnl / total_oracle_pnl * 100 - LOCKED_BASELINE_CAPTURE
                if total_oracle_pnl
                else np.nan,
                "delta_vs_v1_best_capture": total_pnl / total_oracle_pnl * 100 - V1_BEST_CAPTURE
                if total_oracle_pnl
                else np.nan,
                "delta_vs_locked_pnl_eur": total_pnl - LOCKED_BASELINE_PNL_EUR,
            }
        )
    return pl.DataFrame(overall_rows), pl.DataFrame(fold_rows)


def save_fig(fig: plt.Figure, name: str, saved: list[str]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(path.relative_to(OUT_DIR)))


def make_plots(results: pl.DataFrame, fold_metrics: pl.DataFrame) -> list[str]:  # noqa: PLR0915
    saved: list[str] = []
    variants = ["perfect_input", "forecast_primary", "forecast_offshore_ridge_sensitivity"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for variant in variants:
        sub = results.filter(pl.col("variant") == variant)
        axes[0].scatter(sub["actual_price"], sub["predicted_price"], s=8, alpha=0.35, label=variant)
    all_prices = np.concatenate([results["actual_price"].to_numpy(), results["predicted_price"].to_numpy()])
    lo, hi = float(all_prices.min()), float(all_prices.max())
    axes[0].plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Price forecast vs actual")
    axes[0].set_xlabel("Actual EUR/MWh")
    axes[0].set_ylabel("Predicted EUR/MWh")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    for variant in variants:
        sub = fold_metrics.filter(pl.col("variant") == variant).sort("fold")
        axes[1].plot(sub["fold"], sub["wape"], marker="o", label=variant)
    axes[1].set_title("Price WAPE by fold")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("WAPE (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "plot_price_scatter_and_fold_wape.png", saved)

    fig, axes = plt.subplots(len(variants), 1, figsize=(12, 9), sharex=True)
    sample_fold = int(fold_metrics.filter(pl.col("variant") == "forecast_primary").sort("wape")["fold"][len(fold_metrics.filter(pl.col("variant") == "forecast_primary")) // 2])
    for ax, variant in zip(axes, variants, strict=True):
        sub = results.filter((pl.col("variant") == variant) & (pl.col("fold") == sample_fold)).sort("horizon")
        ax.plot(sub["horizon"], sub["actual_price"], color="black", linewidth=1.8, label="actual")
        ax.plot(sub["horizon"], sub["predicted_price"], linestyle="--", label=variant)
        ax.set_title(f"{variant} - fold {sample_fold}")
        ax.set_ylabel("EUR/MWh")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Horizon")
    fig.tight_layout()
    save_fig(fig, "plot_price_trace_median_fold.png", saved)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for variant in variants:
        sub = fold_metrics.filter(pl.col("variant") == variant).sort("fold")
        axes[0].plot(sub["fold"], sub["pnl_eur"].cum_sum(), marker="o", label=variant)
        axes[1].bar(
            np.arange(len(sub)) + (variants.index(variant) - 1) * 0.25,
            sub["pnl_capture"],
            width=0.25,
            label=variant,
        )
    axes[0].set_title("Cumulative greedy PnL")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("EUR")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].axhline(LOCKED_BASELINE_CAPTURE, color="red", linestyle="--", label="locked baseline")
    axes[1].axhline(V1_BEST_CAPTURE, color="purple", linestyle="--", label="v1 best")
    axes[1].set_title("Per-fold PnL capture")
    axes[1].set_xlabel("Fold index")
    axes[1].set_ylabel("% of oracle")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "plot_pnl_cumulative_and_capture.png", saved)

    primary = results.filter(pl.col("variant") == "forecast_primary")
    by_horizon = primary.group_by("horizon").agg(pl.col("residual").mean().alias("mean_residual")).sort("horizon")
    by_hour = primary.with_columns(pl.col("ds").dt.hour().alias("hour")).group_by("hour").agg(
        pl.col("residual").mean().alias("mean_residual"),
        pl.col("residual").quantile(0.1).alias("p10"),
        pl.col("residual").quantile(0.9).alias("p90"),
    ).sort("hour")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(by_horizon["horizon"], by_horizon["mean_residual"], marker="o")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title("Primary residual by horizon")
    axes[0].set_xlabel("Horizon")
    axes[0].set_ylabel("Predicted - actual EUR/MWh")
    axes[0].grid(alpha=0.25)
    axes[1].plot(by_hour["hour"], by_hour["mean_residual"], marker="o")
    axes[1].fill_between(by_hour["hour"], by_hour["p10"], by_hour["p90"], alpha=0.2)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Primary residual by hour")
    axes[1].set_xlabel("UTC hour")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_primary_residual_by_horizon_hour.png", saved)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    counts = primary.group_by("marginal_layer").agg(pl.len().alias("n")).sort("n", descending=True)
    axes[0].bar(counts["marginal_layer"], counts["n"])
    axes[0].set_title("Primary marginal layer distribution")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].scatter(primary["residual_demand_mw"], primary["residual"], s=8, alpha=0.35)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Primary residual vs residual demand")
    axes[1].set_xlabel("Residual demand MW")
    axes[1].set_ylabel("Predicted - actual EUR/MWh")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_primary_layer_and_residual_demand.png", saved)

    return saved


def write_summary(overall: pl.DataFrame, fold_metrics: pl.DataFrame, component_rows: pl.DataFrame, saved_plots: list[str]) -> None:
    primary = overall.filter(pl.col("variant") == "forecast_primary").row(0, named=True)
    perfect = overall.filter(pl.col("variant") == "perfect_input").row(0, named=True)
    sensitivity = overall.filter(pl.col("variant") == "forecast_offshore_ridge_sensitivity").row(0, named=True)
    summary = f"""
    Iter 9 - Deterministic causal pipeline

    Complexity:
    - Reused iter-7 saved forecasts; no retraining.
    - 10 folds x 38h x 3 price variants.
    - Dispatchable availability uses iter-8 oracle proxy max(cap, actual gen) to avoid known cap artifacts.

    Variants:
    - perfect_input: actual supply + actual demand through the stack.
    - forecast_primary: RF solar, Ridge wind_onshore, RF wind_offshore, RF demand, rolling hydro/small renewables.
    - forecast_offshore_ridge_sensitivity: same, but Ridge wind_offshore.

    Main result:
    - forecast_primary price WAPE={primary["wape"]:.2f}%, bias={primary["bias"]:.2f} EUR/MWh.
    - forecast_primary PnL capture={primary["pnl_capture"]:.2f}%,
      delta vs locked={primary["delta_vs_locked_capture"]:.2f} points,
      delta vs v1 best={primary["delta_vs_v1_best_capture"]:.2f} points.
    - perfect_input stack PnL capture={perfect["pnl_capture"]:.2f}%, price WAPE={perfect["wape"]:.2f}%.
    - offshore Ridge sensitivity PnL capture={sensitivity["pnl_capture"]:.2f}%, price WAPE={sensitivity["wape"]:.2f}%.

    Interpretation:
    - Deterministic point pipeline cannot express shortage spikes; continue to stochastic iter 10-12.
    - Compare forecast_primary vs perfect_input to separate component forecast error from synthesis error.
    - PnL result is POC, not deployable, because dispatchable availability still uses an oracle proxy.

    Component forecast inputs:
    {component_rows}

    Overall metrics:
    {overall}

    Fold metrics:
    {fold_metrics}

    Plots saved:
    {chr(10).join(f"- {plot}" for plot in saved_plots)}
    """
    (OUT_DIR / "summary.txt").write_text(textwrap.dedent(summary).strip() + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw_market_data()
    iter08_df = load_iter08_market_data()

    primary_inputs = load_iter7_component_forecasts(raw, PRIMARY_MODELS)
    sensitivity_inputs = load_iter7_component_forecasts(raw, SENSITIVITY_MODELS)

    rows = []
    rows.extend(synthesize_variant_rows(primary_inputs, iter08_df, "perfect_input"))
    rows.extend(synthesize_variant_rows(primary_inputs, iter08_df, "forecast_primary"))
    rows.extend(synthesize_variant_rows(sensitivity_inputs, iter08_df, "forecast_offshore_ridge_sensitivity"))
    results = pl.DataFrame(rows).sort(["variant", "fold", "horizon"])
    overall, fold_metrics = metrics_by_variant(results)
    saved_plots = make_plots(results, fold_metrics)

    component_rows = pl.DataFrame(
        [
            {
                "component": "solar_mw",
                "model": PRIMARY_MODELS["solar"],
                "wape": wape(primary_inputs["gen_solar_actual"].to_numpy(), primary_inputs["gen_solar_forecast"].to_numpy()),
                "bias": bias(primary_inputs["gen_solar_actual"].to_numpy(), primary_inputs["gen_solar_forecast"].to_numpy()),
            },
            {
                "component": "wind_onshore_mw",
                "model": PRIMARY_MODELS["wind_onshore"],
                "wape": wape(
                    primary_inputs["gen_wind_onshore_actual"].to_numpy(),
                    primary_inputs["gen_wind_onshore_forecast"].to_numpy(),
                ),
                "bias": bias(
                    primary_inputs["gen_wind_onshore_actual"].to_numpy(),
                    primary_inputs["gen_wind_onshore_forecast"].to_numpy(),
                ),
            },
            {
                "component": "wind_offshore_mw",
                "model": PRIMARY_MODELS["wind_offshore"],
                "wape": wape(
                    primary_inputs["gen_wind_offshore_actual"].to_numpy(),
                    primary_inputs["gen_wind_offshore_forecast"].to_numpy(),
                ),
                "bias": bias(
                    primary_inputs["gen_wind_offshore_actual"].to_numpy(),
                    primary_inputs["gen_wind_offshore_forecast"].to_numpy(),
                ),
            },
            {
                "component": "demand_mw",
                "model": PRIMARY_MODELS["demand"],
                "wape": wape(primary_inputs["demand"].to_numpy(), primary_inputs["demand_forecast"].to_numpy()),
                "bias": bias(primary_inputs["demand"].to_numpy(), primary_inputs["demand_forecast"].to_numpy()),
            },
        ]
    )

    results.write_parquet(OUT_DIR / "price_forecasts.parquet")
    primary_inputs.write_parquet(OUT_DIR / "component_forecasts_primary.parquet")
    sensitivity_inputs.write_parquet(OUT_DIR / "component_forecasts_offshore_ridge_sensitivity.parquet")
    overall.write_csv(OUT_DIR / "metrics_overall.csv")
    fold_metrics.write_csv(OUT_DIR / "metrics_by_fold.csv")
    component_rows.write_csv(OUT_DIR / "component_forecast_metrics.csv")
    results.group_by(["variant", "marginal_layer"]).agg(pl.len().alias("n")).sort(["variant", "n"], descending=[False, True]).write_csv(
        OUT_DIR / "marginal_layer_counts.csv"
    )
    write_summary(overall, fold_metrics, component_rows, saved_plots)

    print(f"Results written to {OUT_DIR}")
    print(overall)


if __name__ == "__main__":
    main()
