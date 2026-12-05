"""
Iter 12 - Stochastic causal dispatch POC and final write-up.

Complexity:
  - 10 folds x 38h x 5 greedy strategies.
  - No XGBoost, no retraining.
  - Uses iter-11 price scenarios.
  - MIP skipped: current multi-scenario MIP only enforces first-hour non-anticipativity.

Outputs:
  experiments/results/merit_order_iter12_stochastic_dispatch_final/{timestamp}/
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
from energy_trading.evaluation.pnl import quantile_filtered_greedy_pnl
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.types import BatterySpec

ITER09_DIR = Path(__file__).parent / "results/merit_order_iter09_causal_pipeline/20260509_183440"
ITER11_DIR = Path(__file__).parent / "results/merit_order_iter11_joint_price_scenarios/20260509_184351"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter12_stochastic_dispatch_final/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"

LOCKED_BASELINE_CAPTURE = 85.76
V1_BEST_CAPTURE = 90.76


def load_strategy_frame() -> pl.DataFrame:
    deterministic = pl.read_parquet(ITER09_DIR / "price_forecasts.parquet").filter(pl.col("variant") == "forecast_primary").select(
        "fold",
        "test_timestamp",
        "ds",
        "horizon",
        "actual_price",
        pl.col("predicted_price").alias("deterministic_primary"),
    )
    qdf = pl.read_parquet(ITER11_DIR / "price_quantile_forecasts.parquet").select(
        "fold",
        "test_timestamp",
        "ds",
        "horizon",
        "price_q10",
        "price_q50",
        "price_q90",
    )
    scenario_mean = (
        pl.read_parquet(ITER11_DIR / "joint_component_price_scenarios.parquet")
        .group_by(["fold", "test_timestamp", "ds", "horizon"])
        .agg(pl.col("scenario_price").mean().alias("scenario_mean"))
    )
    return deterministic.join(qdf, on=["fold", "test_timestamp", "ds", "horizon"], how="inner").join(
        scenario_mean,
        on=["fold", "test_timestamp", "ds", "horizon"],
        how="inner",
    ).sort(["fold", "horizon"])


def compute_dispatch_metrics(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    battery = BatterySpec(
        name="Iter12_Battery",
        capacity_mwh=2.0,
        initial_soc_mwh=0.0,
        max_charge_power_mw=1.0,
        max_discharge_power_mw=1.0,
        eff_charge=float(np.sqrt(0.90)),
        eff_discharge=float(np.sqrt(0.90)),
        min_soc_mwh=0.0,
        max_soc_mwh=2.0,
        degradation_cost_per_mwh=0.0,
    )
    strategies = {
        "deterministic_primary": "deterministic_primary",
        "scenario_q50": "price_q50",
        "scenario_mean": "scenario_mean",
        "scenario_q90_aggressive": "price_q90",
    }
    fold_rows = []
    for fold in sorted(frame["fold"].unique().to_list()):
        sub = frame.filter(pl.col("fold") == fold).sort("horizon")
        actual = sub["actual_price"].to_numpy()
        oracle = simulated_trading_pnl(actual, actual)
        for strategy, col in strategies.items():
            pred = sub[col].to_numpy()
            pnl = simulated_trading_pnl(actual, pred)
            fold_rows.append(
                {
                    "strategy": strategy,
                    "fold": int(fold),
                    "test_timestamp": sub["test_timestamp"][0],
                    "wape": wape(actual, pred),
                    "bias": bias(actual, pred),
                    "mae": mae(actual, pred),
                    "rmse": rmse(actual, pred),
                    "pnl_eur": pnl,
                    "oracle_pnl_eur": oracle,
                    "pnl_capture": pnl / oracle * 100 if oracle else np.nan,
                }
            )
        q_pnl = quantile_filtered_greedy_pnl(
            actual,
            sub["price_q50"].to_numpy(),
            sub["price_q10"].to_numpy(),
            sub["price_q90"].to_numpy(),
            battery,
        )
        fold_rows.append(
            {
                "strategy": "quantile_filtered_q10_q90",
                "fold": int(fold),
                "test_timestamp": sub["test_timestamp"][0],
                "wape": wape(actual, sub["price_q50"].to_numpy()),
                "bias": bias(actual, sub["price_q50"].to_numpy()),
                "mae": mae(actual, sub["price_q50"].to_numpy()),
                "rmse": rmse(actual, sub["price_q50"].to_numpy()),
                "pnl_eur": q_pnl,
                "oracle_pnl_eur": oracle,
                "pnl_capture": q_pnl / oracle * 100 if oracle else np.nan,
            }
        )

    fold_df = pl.DataFrame(fold_rows)
    overall_rows = []
    for strategy in sorted(fold_df["strategy"].unique().to_list()):
        sub = fold_df.filter(pl.col("strategy") == strategy)
        total_pnl = float(sub["pnl_eur"].sum())
        total_oracle = float(sub["oracle_pnl_eur"].sum())
        capture = total_pnl / total_oracle * 100 if total_oracle else np.nan
        overall_rows.append(
            {
                "strategy": strategy,
                "total_pnl_eur": total_pnl,
                "total_oracle_pnl_eur": total_oracle,
                "pnl_capture": capture,
                "delta_vs_locked_capture": capture - LOCKED_BASELINE_CAPTURE,
                "delta_vs_v1_best_capture": capture - V1_BEST_CAPTURE,
                "mean_wape": float(sub["wape"].mean()),
                "mean_bias": float(sub["bias"].mean()),
            }
        )
    return pl.DataFrame(overall_rows).sort("pnl_capture", descending=True), fold_df


def save_fig(fig: plt.Figure, name: str, saved: list[str]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(path.relative_to(OUT_DIR)))


def make_plots(frame: pl.DataFrame, overall: pl.DataFrame, folds: pl.DataFrame) -> list[str]:
    saved: list[str] = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ordered = overall.sort("pnl_capture")
    axes[0].barh(ordered["strategy"], ordered["pnl_capture"])
    axes[0].axvline(LOCKED_BASELINE_CAPTURE, color="red", linestyle="--", label="locked")
    axes[0].axvline(V1_BEST_CAPTURE, color="purple", linestyle="--", label="v1 best")
    axes[0].set_title("Total PnL capture")
    axes[0].set_xlabel("% oracle")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8)
    for strategy in overall["strategy"].to_list():
        sub = folds.filter(pl.col("strategy") == strategy).sort("fold")
        axes[1].plot(sub["fold"], sub["pnl_eur"].cum_sum(), marker="o", label=strategy)
    axes[1].set_title("Cumulative PnL")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("EUR")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "plot_strategy_pnl_capture_and_cumulative.png", saved)

    sample = frame.filter(pl.col("fold") == 10).sort("horizon")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(sample["horizon"], sample["price_q10"], sample["price_q90"], alpha=0.25, label="scenario q10-q90")
    ax.plot(sample["horizon"], sample["actual_price"], color="black", linewidth=1.8, label="actual")
    ax.plot(sample["horizon"], sample["deterministic_primary"], linestyle="--", label="deterministic")
    ax.plot(sample["horizon"], sample["price_q50"], linestyle=":", label="q50")
    ax.plot(sample["horizon"], sample["scenario_mean"], linestyle="-.", label="scenario mean")
    ax.set_title("Price forecasts for dispatch - fold 10")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("EUR/MWh")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "plot_dispatch_price_inputs_fold10.png", saved)

    fig, ax = plt.subplots(figsize=(10, 5))
    for strategy in overall["strategy"].to_list():
        sub = folds.filter(pl.col("strategy") == strategy).sort("fold")
        ax.plot(sub["fold"], sub["pnl_capture"], marker="o", label=strategy)
    ax.axhline(LOCKED_BASELINE_CAPTURE, color="red", linestyle="--", label="locked")
    ax.set_title("Per-fold PnL capture")
    ax.set_xlabel("Fold")
    ax.set_ylabel("% oracle")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, "plot_per_fold_capture.png", saved)

    return saved


def write_summary(overall: pl.DataFrame, folds: pl.DataFrame, saved_plots: list[str]) -> None:
    best = overall.row(0, named=True)
    summary = f"""
    Iter 12 - Stochastic causal dispatch final POC

    Complexity:
    - 10 folds x 38h x 5 greedy strategies.
    - No XGBoost, no retraining.
    - MIP skipped because current stochastic MIP only enforces first-hour non-anticipativity.

    Best strategy:
    - {best["strategy"]}: PnL capture={best["pnl_capture"]:.2f}%, total PnL={best["total_pnl_eur"]:.2f} EUR.
    - Delta vs locked baseline={best["delta_vs_locked_capture"]:.2f} points.
    - Delta vs v1 best={best["delta_vs_v1_best_capture"]:.2f} points.

    Overall:
    {overall}

    Fold metrics:
    {folds}

    Final conclusion:
    - Stochastic greedy dispatch improves over the deterministic causal point pipeline if its capture is higher,
      but the causal stack remains far below the locked direct-price baseline.
    - Main blockers: price synthesis error, wind/solar forecast error, and undercovered true spike hours.
    - Continue future work only if the next workstream targets those blockers directly.

    Future ideas:
    - Calibrate import/export and cross-border residual supply as an explicit stack layer.
    - Add weather/NWP features for wind and solar.
    - Replace stepwise stack with probabilistic residual-demand-to-price curve.
    - Make scarcity spike model event-conditioned, not random premium.
    - Implement full-horizon non-anticipative stochastic MIP before trusting stochastic dispatch PnL.

    Plots saved:
    {chr(10).join(f"- {plot}" for plot in saved_plots)}
    """
    (OUT_DIR / "summary.txt").write_text(textwrap.dedent(summary).strip() + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_strategy_frame()
    overall, folds = compute_dispatch_metrics(frame)
    saved_plots = make_plots(frame, overall, folds)

    frame.write_parquet(OUT_DIR / "dispatch_price_inputs.parquet")
    overall.write_csv(OUT_DIR / "dispatch_strategy_metrics.csv")
    folds.write_csv(OUT_DIR / "dispatch_fold_metrics.csv")
    write_summary(overall, folds, saved_plots)

    print(f"Results written to {OUT_DIR}")
    print(overall)


if __name__ == "__main__":
    main()
