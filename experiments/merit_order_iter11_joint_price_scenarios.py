"""
Iter 11 - Demand uncertainty plus joint price scenario synthesis.

Complexity:
  - 10 folds x 38h x 20 joint scenarios.
  - No XGBoost, no retraining, no MIP.
  - Block residual bootstrap preserves component co-movement.
  - Scarcity states receive sampled upside price-tail premia.

Outputs:
  experiments/results/merit_order_iter11_joint_price_scenarios/{timestamp}/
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
    load_market_data as load_iter08_market_data,
)
from merit_order_iter09_causal_pipeline import _lookup_cost, cost_lookup_for_fold

from energy_trading.evaluation.metrics import bias, mae, rmse, wape
from energy_trading.merit_order.plant_taxonomy import gen_to_cap
from energy_trading.merit_order.supply_stack import build_supply_stack, marginal_layer, synthesise_price

ITER09_DIR = Path(__file__).parent / "results/merit_order_iter09_causal_pipeline/20260509_183440"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter11_joint_price_scenarios/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"
N_SCENARIOS = 20
QUANTILES = [0.1, 0.5, 0.9]

COMPONENTS = [
    "gen_solar",
    "gen_wind_onshore",
    "gen_wind_offshore",
    "demand",
]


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


def load_points() -> pl.DataFrame:
    return pl.read_parquet(ITER09_DIR / "component_forecasts_primary.parquet").sort(["fold", "horizon"])


def residual_table(points: pl.DataFrame) -> pl.DataFrame:
    return points.select(
        "fold",
        "horizon",
        (pl.col("gen_solar_actual") - pl.col("gen_solar_forecast")).alias("gen_solar_residual"),
        (pl.col("gen_wind_onshore_actual") - pl.col("gen_wind_onshore_forecast")).alias("gen_wind_onshore_residual"),
        (pl.col("gen_wind_offshore_actual") - pl.col("gen_wind_offshore_forecast")).alias("gen_wind_offshore_residual"),
        (pl.col("demand") - pl.col("demand_forecast")).alias("demand_residual"),
    )


def price_tail_pool() -> np.ndarray:
    prices = pl.read_parquet(ITER09_DIR / "price_forecasts.parquet")
    primary = prices.filter(pl.col("variant") == "forecast_primary").with_columns(
        (pl.col("actual_price") - pl.col("predicted_price")).alias("actual_minus_predicted")
    )
    scarcity_positive = primary.filter(
        (pl.col("marginal_layer") == "scarcity") & (pl.col("actual_minus_predicted") > 0)
    )["actual_minus_predicted"].to_numpy()
    positive = primary.filter(pl.col("actual_minus_predicted") > 0)["actual_minus_predicted"].to_numpy()
    if len(scarcity_positive) >= 10:
        return scarcity_positive
    return positive if len(positive) else np.array([0.0])


def clip_component(name: str, value: float, row: dict[str, object]) -> float:
    value = max(value, 0.0)
    if name == "gen_solar":
        value = min(value, _clean_mw(row["cap_solar"]))
    return value


def build_joint_scenarios(points: pl.DataFrame, iter08_df: pl.DataFrame) -> pl.DataFrame:
    residuals = residual_table(points)
    tail_pool = price_tail_pool()
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(123)
    residual_demand_threshold = float(points["demand"].quantile(0.75))

    for fold in sorted(points["fold"].unique().to_list()):
        fold_points = points.filter(pl.col("fold") == fold).sort("horizon")
        cost_lookup = cost_lookup_for_fold(fold_points["test_timestamp"][0], iter08_df)
        residual_pool = residuals.filter(pl.col("fold") != fold)
        pool_indices = np.arange(len(residual_pool))

        for scenario_id in range(1, N_SCENARIOS + 1):
            sampled_indices = rng.choice(pool_indices, size=len(fold_points), replace=True)
            sampled_residuals = residual_pool[sampled_indices]
            for row, res in zip(fold_points.iter_rows(named=True), sampled_residuals.iter_rows(named=True), strict=True):
                component_values = {
                    "gen_solar": clip_component("gen_solar", row["gen_solar_forecast"] + res["gen_solar_residual"], row),
                    "gen_wind_onshore": clip_component(
                        "gen_wind_onshore",
                        row["gen_wind_onshore_forecast"] + res["gen_wind_onshore_residual"],
                        row,
                    ),
                    "gen_wind_offshore": clip_component(
                        "gen_wind_offshore",
                        row["gen_wind_offshore_forecast"] + res["gen_wind_offshore_residual"],
                        row,
                    ),
                    "demand": clip_component("demand", row["demand_forecast"] + res["demand_residual"], row),
                }
                renewable_supply = {
                    "gen_solar": component_values["gen_solar"],
                    "gen_wind_onshore": component_values["gen_wind_onshore"],
                    "gen_wind_offshore": component_values["gen_wind_offshore"],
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
                quarter = _quarter_key(row["ds"])
                plant_costs = {col: _lookup_cost(cost_lookup, quarter, col) for col in DISPATCHABLE_ORDER}
                stack = build_supply_stack(
                    timestamp=row["ds"],
                    renewable_supply_mw=renewable_supply,
                    dispatchable_capacity_mw=dispatchable_capacity,
                    plant_marginal_costs=plant_costs,
                    dispatchable_order=DISPATCHABLE_ORDER,
                    renewable_marginal_cost_eur_per_mwh=_lookup_cost(cost_lookup, quarter, "renewables_surplus"),
                )
                demand_mw = component_values["demand"]
                base_price = synthesise_price(
                    stack,
                    demand_mw,
                    scarcity_price_eur_per_mwh=_lookup_cost(cost_lookup, quarter, "scarcity"),
                )
                layer = marginal_layer(stack, demand_mw)
                residual_demand = demand_mw - sum(renewable_supply.values())
                spike_probability = 0.0
                if layer == "scarcity":
                    spike_probability = 0.45
                elif demand_mw >= residual_demand_threshold:
                    spike_probability = 0.15
                tail_premium = float(rng.choice(tail_pool)) if rng.random() < spike_probability else 0.0
                rows.append(
                    {
                        "fold": int(row["fold"]),
                        "test_timestamp": row["test_timestamp"],
                        "ds": row["ds"],
                        "horizon": int(row["horizon"]),
                        "scenario_id": scenario_id,
                        "actual_price": float(row["price"]),
                        "base_price": base_price,
                        "tail_premium": tail_premium,
                        "scenario_price": base_price + tail_premium,
                        "marginal_layer": layer,
                        "residual_demand_mw": residual_demand,
                        "gen_solar_scenario": component_values["gen_solar"],
                        "gen_wind_onshore_scenario": component_values["gen_wind_onshore"],
                        "gen_wind_offshore_scenario": component_values["gen_wind_offshore"],
                        "demand_scenario": demand_mw,
                    }
                )
    return pl.DataFrame(rows)


def quantile_forecasts(scenarios: pl.DataFrame) -> pl.DataFrame:
    return (
        scenarios.group_by(["fold", "test_timestamp", "ds", "horizon"])
        .agg(
            pl.col("actual_price").first(),
            pl.col("scenario_price").quantile(0.1).alias("price_q10"),
            pl.col("scenario_price").quantile(0.5).alias("price_q50"),
            pl.col("scenario_price").quantile(0.9).alias("price_q90"),
            pl.col("base_price").quantile(0.5).alias("base_price_q50"),
            pl.col("tail_premium").mean().alias("mean_tail_premium"),
            pl.col("marginal_layer").mode().first().alias("mode_marginal_layer"),
        )
        .sort(["fold", "horizon"])
    )


def compute_metrics(qdf: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    actual = qdf["actual_price"].to_numpy()
    rows = []
    for q, col in [(0.1, "price_q10"), (0.5, "price_q50"), (0.9, "price_q90")]:
        pred = qdf[col].to_numpy()
        rows.append(
            {
                "quantile": q,
                "coverage": float(np.mean(actual <= pred)),
                "coverage_error": abs(float(np.mean(actual <= pred)) - q),
                "wape": wape(actual, pred),
                "bias": bias(actual, pred),
                "mae": mae(actual, pred),
                "rmse": rmse(actual, pred),
            }
        )
    spike_threshold = float(np.quantile(actual, 0.9))
    spike = qdf.filter(pl.col("actual_price") >= spike_threshold)
    spike_rows = pl.DataFrame(
        [
            {
                "segment": "top_decile_actual_price",
                "threshold": spike_threshold,
                "n": len(spike),
                "q90_coverage": float(np.mean(spike["actual_price"].to_numpy() <= spike["price_q90"].to_numpy())),
                "q90_mean_bias": bias(spike["actual_price"].to_numpy(), spike["price_q90"].to_numpy()),
                "q90_wape": wape(spike["actual_price"].to_numpy(), spike["price_q90"].to_numpy()),
            }
        ]
    )
    return pl.DataFrame(rows), spike_rows


def save_fig(fig: plt.Figure, name: str, saved: list[str]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(path.relative_to(OUT_DIR)))


def make_plots(scenarios: pl.DataFrame, qdf: pl.DataFrame, coverage: pl.DataFrame) -> list[str]:  # noqa: PLR0915
    saved: list[str] = []
    sample_fold = 10
    sample = qdf.filter(pl.col("fold") == sample_fold).sort("horizon")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.fill_between(sample["horizon"], sample["price_q10"], sample["price_q90"], alpha=0.25, label="q10-q90")
    ax.plot(sample["horizon"], sample["actual_price"], color="black", linewidth=1.8, label="actual")
    ax.plot(sample["horizon"], sample["price_q50"], linestyle="--", label="q50")
    ax.plot(sample["horizon"], sample["base_price_q50"], linestyle=":", label="base q50")
    ax.set_title("Joint price scenario fan - fold 10")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("EUR/MWh")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "plot_price_scenario_fan_fold10.png", saved)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(coverage["quantile"], coverage["coverage"], marker="o")
    axes[0].plot([0.1, 0.9], [0.1, 0.9], color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Price quantile coverage")
    axes[0].set_xlabel("Nominal quantile")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(qdf["actual_price"], qdf["price_q90"], s=12, alpha=0.5)
    lo = float(min(qdf["actual_price"].min(), qdf["price_q90"].min()))
    hi = float(max(qdf["actual_price"].max(), qdf["price_q90"].max()))
    axes[1].plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
    axes[1].set_title("q90 vs actual price")
    axes[1].set_xlabel("Actual")
    axes[1].set_ylabel("q90")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_price_coverage_and_q90_scatter.png", saved)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    counts = scenarios.group_by("marginal_layer").agg(pl.len().alias("n")).sort("n", descending=True)
    axes[0].bar(counts["marginal_layer"], counts["n"])
    axes[0].set_title("Scenario marginal layer distribution")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].hist(scenarios["tail_premium"], bins=40)
    axes[1].set_title("Scarcity tail premium distribution")
    axes[1].set_xlabel("EUR/MWh")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_layer_distribution_and_tail_premium.png", saved)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(scenarios["residual_demand_mw"], scenarios["scenario_price"], s=5, alpha=0.15)
    ax.set_title("Scenario price vs residual demand")
    ax.set_xlabel("Residual demand MW")
    ax.set_ylabel("Scenario price EUR/MWh")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "plot_scenario_price_vs_residual_demand.png", saved)

    return saved


def write_summary(coverage: pl.DataFrame, spike: pl.DataFrame, saved_plots: list[str]) -> None:
    summary = f"""
    Iter 11 - Joint price scenario synthesis

    Complexity:
    - 10 folds x 38h x {N_SCENARIOS} joint scenarios.
    - No XGBoost, no retraining, no MIP.
    - Block residual bootstrap preserves component co-movement.
    - Scarcity states receive sampled upside price-tail premia.

    Coverage:
    {coverage}

    Spike diagnostics:
    {spike}

    Interpretation:
    - Price q90 coverage is the key metric for shortage spikes.
    - This is a POC scenario generator for iter 12 dispatch, not final calibrated probabilistic forecasting.
    - If q90 still undercovers spike hours, iter 12 should treat this as residual risk.

    Plots saved:
    {chr(10).join(f"- {plot}" for plot in saved_plots)}
    """
    (OUT_DIR / "summary.txt").write_text(textwrap.dedent(summary).strip() + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    points = load_points()
    iter08_df = load_iter08_market_data()
    scenarios = build_joint_scenarios(points, iter08_df)
    qdf = quantile_forecasts(scenarios)
    coverage, spike = compute_metrics(qdf)
    saved_plots = make_plots(scenarios, qdf, coverage)

    scenarios.write_parquet(OUT_DIR / "joint_component_price_scenarios.parquet")
    qdf.write_parquet(OUT_DIR / "price_quantile_forecasts.parquet")
    coverage.write_csv(OUT_DIR / "price_quantile_coverage.csv")
    spike.write_csv(OUT_DIR / "spike_tail_diagnostics.csv")
    scenarios.group_by("marginal_layer").agg(pl.len().alias("n")).sort("n", descending=True).write_csv(
        OUT_DIR / "scenario_marginal_layer_counts.csv"
    )
    write_summary(coverage, spike, saved_plots)

    print(f"Results written to {OUT_DIR}")
    print(coverage)
    print(spike)


if __name__ == "__main__":
    main()
