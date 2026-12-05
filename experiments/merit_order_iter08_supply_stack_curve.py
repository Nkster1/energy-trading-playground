"""
Iter 8 - Empirical supply stack and deterministic price synthesis validation.

This is the "perfect inputs" validation for the causal merit-order pipeline:
actual uncensored supply + actual demand + actual dispatchable capacities ->
quarterly calibrated supply stack -> synthesised day-ahead price.

Outputs are written to:
  experiments/results/merit_order_iter08_supply_stack_curve/{timestamp}/
"""

from __future__ import annotations

import math
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.evaluation.metrics import bias, mae, rmse, wape
from energy_trading.merit_order.plant_taxonomy import NUCLEAR_CUTOFF, gen_to_cap
from energy_trading.merit_order.supply_stack import build_supply_stack, marginal_layer, synthesise_price

PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
POST_2019_CUTOFF = datetime(2019, 1, 1, tzinfo=UTC)
NUCLEAR_CUTOFF_DT = datetime.fromisoformat(NUCLEAR_CUTOFF).replace(tzinfo=UTC)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter08_supply_stack_curve/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"

LOW_COST_SUPPLY_COLS = [
    "gen_solar",
    "gen_wind_onshore",
    "gen_wind_offshore",
    "gen_hydro_run_of_river",
    "gen_biomass",
    "gen_waste",
    "gen_other_renewable",
    "gen_geothermal",
    "gen_nuclear",
]

DISPATCHABLE_ORDER = [
    "gen_hydro_reservoir",
    "gen_hydro_pumped",
    "gen_lignite",
    "gen_hard_coal",
    "gen_fossil_gas",
    "gen_coal_gas",
    "gen_other",
    "gen_oil",
]

LITERATURE_FALLBACK_COSTS = {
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

MIN_COST_OBS = 30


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


def load_market_data() -> pl.DataFrame:
    df = pl.read_parquet(PARQUET_PATH)
    required = {"timestamp", "demand", "price", *LOW_COST_SUPPLY_COLS, *DISPATCHABLE_ORDER}
    required.update(gen_to_cap(col) for col in DISPATCHABLE_ORDER)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return (
        df.filter(pl.col("timestamp") >= POST_2019_CUTOFF)
        .select(sorted(required))
        .drop_nulls(["timestamp", "demand", "price"])
        .sort("timestamp")
        .with_columns(
            pl.format("{}Q{}", pl.col("timestamp").dt.year(), pl.col("timestamp").dt.quarter()).alias("quarter"),
            pl.sum_horizontal([pl.col(col).fill_null(0.0).clip(0.0, None) for col in LOW_COST_SUPPLY_COLS]).alias(
                "low_cost_supply_mw"
            ),
        )
        .with_columns((pl.col("demand") - pl.col("low_cost_supply_mw")).alias("residual_demand_mw"))
    )


def assign_marginal_layers(df: pl.DataFrame) -> pl.DataFrame:
    layers: list[str] = []
    for row in df.iter_rows(named=True):
        residual = _clean_mw(row["demand"]) - sum(_clean_mw(row[col]) for col in LOW_COST_SUPPLY_COLS)
        if residual <= 0:
            layers.append("renewables_surplus")
            continue

        remaining = residual
        assigned = "scarcity"
        for plant in DISPATCHABLE_ORDER:
            available_capacity = max(_clean_mw(row[gen_to_cap(plant)]), _clean_mw(row[plant]))
            remaining -= available_capacity
            if remaining <= 0:
                assigned = plant
                break
        layers.append(assigned)

    return df.with_columns(pl.Series("marginal_layer", layers))


def calibrate_quarterly_costs(df: pl.DataFrame) -> pl.DataFrame:
    by_quarter = df.group_by(["quarter", "marginal_layer"]).agg(
        pl.col("price").median().alias("median_price"),
        pl.len().alias("n_obs"),
    )
    global_costs = {
        row["marginal_layer"]: (float(row["median_price"]), int(row["n_obs"]))
        for row in df.group_by("marginal_layer").agg(
            pl.col("price").median().alias("median_price"),
            pl.len().alias("n_obs"),
        ).iter_rows(named=True)
    }
    quarter_costs = {
        (row["quarter"], row["marginal_layer"]): (float(row["median_price"]), int(row["n_obs"]))
        for row in by_quarter.iter_rows(named=True)
    }

    rows: list[dict[str, object]] = []
    for quarter in sorted(df["quarter"].unique().to_list()):
        prev_cost = -1_000.0
        for layer in ["renewables_surplus", *DISPATCHABLE_ORDER, "scarcity"]:
            q_key = (quarter, layer)
            if q_key in quarter_costs and quarter_costs[q_key][1] >= MIN_COST_OBS:
                raw_cost, n_obs = quarter_costs[q_key]
                source = "quarter_median"
            elif layer in global_costs:
                raw_cost, n_obs = global_costs[layer]
                source = "global_median"
            else:
                raw_cost, n_obs = LITERATURE_FALLBACK_COSTS[layer], 0
                source = "fallback"

            if layer != "renewables_surplus":
                raw_cost = max(raw_cost, prev_cost)
            if layer == "scarcity":
                raw_cost = max(raw_cost, prev_cost + 50.0)

            rows.append(
                {
                    "quarter": quarter,
                    "layer": layer,
                    "marginal_cost_eur_per_mwh": raw_cost,
                    "source": source,
                    "n_obs": n_obs,
                }
            )
            prev_cost = raw_cost

    return pl.DataFrame(rows)


def synthesize_prices(df: pl.DataFrame, costs: pl.DataFrame) -> pl.DataFrame:
    cost_lookup = {
        (row["quarter"], row["layer"]): float(row["marginal_cost_eur_per_mwh"])
        for row in costs.iter_rows(named=True)
    }

    predicted_prices: list[float] = []
    predicted_layers: list[str] = []
    for row in df.iter_rows(named=True):
        quarter = row["quarter"]
        renewable_supply = {col: _clean_mw(row[col]) for col in LOW_COST_SUPPLY_COLS}
        dispatchable_capacity = {col: max(_clean_mw(row[gen_to_cap(col)]), _clean_mw(row[col])) for col in DISPATCHABLE_ORDER}
        plant_costs = {col: cost_lookup[(quarter, col)] for col in DISPATCHABLE_ORDER}
        stack = build_supply_stack(
            timestamp=row["timestamp"],
            renewable_supply_mw=renewable_supply,
            dispatchable_capacity_mw=dispatchable_capacity,
            plant_marginal_costs=plant_costs,
            dispatchable_order=DISPATCHABLE_ORDER,
            renewable_marginal_cost_eur_per_mwh=cost_lookup[(quarter, "renewables_surplus")],
        )
        predicted_prices.append(
            synthesise_price(
                stack,
                _clean_mw(row["demand"]),
                scarcity_price_eur_per_mwh=cost_lookup[(quarter, "scarcity")],
            )
        )
        predicted_layers.append(marginal_layer(stack, _clean_mw(row["demand"])))

    return df.with_columns(
        pl.Series("synthesised_price", predicted_prices),
        pl.Series("synthesised_layer", predicted_layers),
        (pl.Series("synthesised_price", predicted_prices) - pl.col("price")).alias("residual"),
    )


def _metrics_row(name: str, frame: pl.DataFrame) -> dict[str, object]:
    actual = frame["price"].to_numpy()
    predicted = frame["synthesised_price"].to_numpy()
    return {
        "segment": name,
        "n": len(frame),
        "wape": wape(actual, predicted),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "bias": bias(actual, predicted),
        "actual_mean": float(np.mean(actual)),
        "synthesised_mean": float(np.mean(predicted)),
    }


def compute_metrics(results: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    overall_rows = [
        _metrics_row("post_2019_all", results),
        _metrics_row("post_nuclear_exit", results.filter(pl.col("timestamp") >= NUCLEAR_CUTOFF_DT)),
    ]
    by_quarter = results.group_by("quarter").agg(pl.len().alias("n")).sort("quarter")
    quarter_rows = [_metrics_row(row["quarter"], results.filter(pl.col("quarter") == row["quarter"])) for row in by_quarter.iter_rows(named=True)]
    by_layer_rows = [
        _metrics_row(row["marginal_layer"], results.filter(pl.col("marginal_layer") == row["marginal_layer"]))
        for row in results.group_by("marginal_layer").agg(pl.len().alias("n")).sort("marginal_layer").iter_rows(named=True)
    ]
    return pl.DataFrame(overall_rows), pl.DataFrame(quarter_rows), pl.DataFrame(by_layer_rows)


def save_fig(fig: plt.Figure, name: str, saved_plots: list[str]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(str(path.relative_to(OUT_DIR)))


def make_plots(results: pl.DataFrame, costs: pl.DataFrame) -> list[str]:  # noqa: PLR0915
    saved: list[str] = []
    sample = results.sort("timestamp").tail(24 * 21)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sample["timestamp"], sample["price"], label="Actual", linewidth=1.2)
    ax.plot(sample["timestamp"], sample["synthesised_price"], label="Synthesised", linewidth=1.2)
    ax.set_title("Synthesised vs actual price - last 21 days")
    ax.set_ylabel("EUR/MWh")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_price_trace_last_21d.png", saved)

    actual = results["price"].to_numpy()
    predicted = results["synthesised_price"].to_numpy()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(actual, predicted, s=4, alpha=0.15)
    lo = float(min(actual.min(), predicted.min()))
    hi = float(max(actual.max(), predicted.max()))
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1)
    ax.set_title("Synthesised vs actual price")
    ax.set_xlabel("Actual EUR/MWh")
    ax.set_ylabel("Synthesised EUR/MWh")
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_price_scatter.png", saved)

    by_month = (
        results.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("month"))
        .group_by("month")
        .agg(
            pl.col("price").alias("actual_prices"),
            pl.col("synthesised_price").alias("synthesised_prices"),
        )
        .sort("month")
    )
    month_labels = []
    month_wape = []
    for row in by_month.iter_rows(named=True):
        month_labels.append(row["month"])
        month_wape.append(wape(np.array(row["actual_prices"]), np.array(row["synthesised_prices"])))
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(month_labels, month_wape, marker="o", linewidth=1)
    ax.set_title("Monthly synthesis WAPE")
    ax.set_ylabel("WAPE (%)")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_monthly_wape.png", saved)

    by_hour = results.with_columns(pl.col("timestamp").dt.hour().alias("hour")).group_by("hour").agg(
        pl.col("residual").mean().alias("mean_residual"),
        pl.col("residual").quantile(0.1).alias("p10_residual"),
        pl.col("residual").quantile(0.9).alias("p90_residual"),
    ).sort("hour")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(by_hour["hour"], by_hour["mean_residual"], marker="o", label="mean")
    ax.fill_between(
        by_hour["hour"].to_numpy(),
        by_hour["p10_residual"].to_numpy(),
        by_hour["p90_residual"].to_numpy(),
        alpha=0.2,
        label="p10-p90",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Residual by hour of day")
    ax.set_xlabel("UTC hour")
    ax.set_ylabel("Synthesised - actual EUR/MWh")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_residual_by_hour.png", saved)

    counts = results.group_by("marginal_layer").agg(pl.len().alias("n")).sort("n", descending=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(counts["marginal_layer"], counts["n"], color="#4C78A8")
    ax.set_title("Assigned marginal layer distribution")
    ax.set_ylabel("Hours")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "plot_marginal_layer_distribution.png", saved)

    cost_wide = costs.pivot(index="quarter", on="layer", values="marginal_cost_eur_per_mwh").sort("quarter")
    fig, ax = plt.subplots(figsize=(13, 5))
    for layer in ["renewables_surplus", *DISPATCHABLE_ORDER, "scarcity"]:
        if layer in cost_wide.columns:
            ax.plot(cost_wide["quarter"], cost_wide[layer], marker="o", linewidth=1, label=layer)
    ax.set_title("Quarterly calibrated marginal costs")
    ax.set_ylabel("EUR/MWh")
    ax.tick_params(axis="x", rotation=90)
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_quarterly_marginal_costs.png", saved)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(results["residual_demand_mw"], results["residual"], s=4, alpha=0.12)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Price residual vs residual demand")
    ax.set_xlabel("Demand minus low-cost supply (MW)")
    ax.set_ylabel("Synthesised - actual EUR/MWh")
    ax.grid(alpha=0.3)
    save_fig(fig, "plot_residual_vs_residual_demand.png", saved)

    return saved


def write_summary(
    overall: pl.DataFrame,
    by_quarter: pl.DataFrame,
    by_layer: pl.DataFrame,
    costs: pl.DataFrame,
    saved_plots: list[str],
) -> None:
    overall_dict = {row["segment"]: row for row in overall.iter_rows(named=True)}
    all_row = overall_dict["post_2019_all"]
    post_nuclear_row = overall_dict["post_nuclear_exit"]
    marginal_counts = by_layer.select(["segment", "n", "wape", "bias"]).sort("n", descending=True)
    cost_sources = costs.group_by("source").agg(pl.len().alias("n")).sort("source")

    summary = f"""
    Iter 8 - Empirical supply stack and deterministic price synthesis

    Protocol:
    - Data window: post-2019 DE_LU hourly data.
    - Inputs: actual low-cost generation, actual demand, and actual dispatchable capacities.
    - Calibration: quarterly median observed price by assigned marginal layer, with monotonic
      layer costs and global/literature fallback for sparse layers.
    - Nuclear is included as actual low-cost supply before the 2023-04-15 exit so the historical
      validation is not artificially short supply.

    Overall metrics:
    - Post-2019 all: WAPE={all_row["wape"]:.2f}%, MAE={all_row["mae"]:.2f}, RMSE={all_row["rmse"]:.2f},
      bias={all_row["bias"]:.2f} EUR/MWh, n={all_row["n"]}
    - Post-nuclear-exit: WAPE={post_nuclear_row["wape"]:.2f}%, MAE={post_nuclear_row["mae"]:.2f},
      RMSE={post_nuclear_row["rmse"]:.2f}, bias={post_nuclear_row["bias"]:.2f} EUR/MWh,
      n={post_nuclear_row["n"]}

    Interpretation:
    - This is the price-synthesis error floor with perfect physical inputs, not the end-to-end
      forecast result.
    - Residuals remain large because a stepwise plant stack cannot represent fuel-price drift,
      negative bidding, imports/exports, pumped-storage arbitrage, scarcity premia, or within-plant
      bid heterogeneity.
    - Iter 9 should only proceed end-to-end after keeping these residual diagnostics visible.

    Cost-source counts:
    {cost_sources}

    Marginal-layer metrics:
    {marginal_counts}

    Worst quarters by WAPE:
    {by_quarter.sort("wape", descending=True).head(8).select(["segment", "n", "wape", "bias"])}

    Plots saved:
    {chr(10).join(f"- {plot}" for plot in saved_plots)}
    """
    (OUT_DIR / "summary.txt").write_text(textwrap.dedent(summary).strip() + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = assign_marginal_layers(load_market_data())
    costs = calibrate_quarterly_costs(df)
    results = synthesize_prices(df, costs)
    overall, by_quarter, by_layer = compute_metrics(results)
    saved_plots = make_plots(results, costs)

    results.write_parquet(OUT_DIR / "synthesised_prices.parquet")
    costs.write_csv(OUT_DIR / "calibrated_marginal_costs.csv")
    overall.write_csv(OUT_DIR / "metrics_overall.csv")
    by_quarter.write_csv(OUT_DIR / "metrics_by_quarter.csv")
    by_layer.write_csv(OUT_DIR / "metrics_by_marginal_layer.csv")
    results.group_by("marginal_layer").agg(pl.len().alias("n")).sort("n", descending=True).write_csv(
        OUT_DIR / "marginal_layer_counts.csv"
    )
    write_summary(overall, by_quarter, by_layer, costs, saved_plots)

    print(f"Results written to {OUT_DIR}")
    print(overall)


if __name__ == "__main__":
    main()
