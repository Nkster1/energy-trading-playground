"""
Residual-Demand-to-Price Curve POC

Fits empirical binned quantile curves from (residual_demand, price) pairs and
compares them to the deterministic supply-stack synthesiser from iter 08/09.

Three-way analysis:
  A. Perfect residual demand  → price curve synthesis (synthesis error only)
  B. Forecasted residual demand → price curve synthesis (compound error)
  C. Quarter-conditioned vs global curve (time-regime conditioning benefit)

Outputs are written to:
  experiments/results/residual_price_curve_poc/{timestamp}/

Required plots (all use Agg backend):
  01_scatter_with_curves.png
  02_calibration_by_bin.png
  03_price_trace_representative_month.png
  04_tail_error_top5pct.png
  05_quarter_curve_comparison.png
  06_pnl_comparison.png
"""

from __future__ import annotations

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

from energy_trading.evaluation.metrics import bias, mae, wape
from energy_trading.evaluation.simple_battery_simulator import simulated_trading_pnl
from energy_trading.merit_order.plant_taxonomy import RENEWABLES_UNCENSORED
from energy_trading.merit_order.residual_price_curve import (
    QuarterConditionedResidualPriceCurve,
    ResidualPriceCurve,
    add_quarter_column,
    compute_residual_demand,
)

PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
ITER09_DIR = Path(__file__).parent / "results/merit_order_iter09_causal_pipeline/20260509_183440"
ITER08_METRICS = Path(__file__).parent / "results/merit_order_iter08_supply_stack_curve/20260509_175543/metrics_overall.csv"

POST_2019_CUTOFF = datetime(2019, 1, 1, tzinfo=UTC)
N_BINS = 20

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/residual_price_curve_poc/{TIMESTAMP}"
PLOTS_DIR = OUT_DIR / "plots"

LOCKED_BASELINE_CAPTURE = 85.76
SUPPLY_STACK_WAPE_POST2019 = 29.94   # from iter08 metrics_overall.csv


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_post2019() -> pl.DataFrame:
    df = pl.read_parquet(PARQUET_PATH).rename({"timestamp": "ds"}).sort("ds")
    df = df.filter(pl.col("ds") >= POST_2019_CUTOFF)
    df = df.filter(pl.col("price").is_not_null())
    # Add residual demand
    rd = compute_residual_demand(df, demand_col="demand", renewable_cols=RENEWABLES_UNCENSORED)
    df = df.with_columns(rd.alias("residual_demand"))
    # Add quarter
    df = add_quarter_column(df, ts_col="ds")
    return df


def load_iter09_perfect_input() -> pl.DataFrame:
    """Load iter09 perfect-input price forecasts (actual supply/demand → supply stack)."""
    pf = pl.read_parquet(ITER09_DIR / "price_forecasts.parquet")
    return pf.filter(pl.col("variant") == "perfect_input")


# ---------------------------------------------------------------------------
# Time-series CV split helpers  (3-fold subset for PnL — saves time)
# ---------------------------------------------------------------------------

def three_fold_splits(df: pl.DataFrame, n_folds: int = 3) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    """Simple expanding-window CV on chronological order.

    Splits the data into (n_folds + 1) equal chunks.  Fold i uses chunks 0..i
    as training and chunk i+1 as test.  Always produces non-empty test sets.
    """
    df = df.sort("ds")
    n = len(df)
    chunk_size = n // (n_folds + 1)
    splits = []
    for i in range(n_folds):
        # training: first (i+1) chunks
        train_end = chunk_size * (i + 1)
        # test: chunk (i+1)
        test_start = train_end
        test_end = test_start + chunk_size
        # Make sure test slice is non-empty
        if test_end > n:
            test_end = n
        if test_start >= test_end:
            break
        train = df.slice(0, train_end)
        test = df.slice(test_start, test_end - test_start)
        splits.append((train, test))
    return splits


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "wape": float(wape(actual, predicted)),
        "mae": float(mae(actual, predicted)),
        "bias": float(bias(actual, predicted)),
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading post-2019 data …")
    df = load_post2019()
    print(f"  post-2019 rows: {len(df):,}  | price range: {df['price'].min():.1f} – {df['price'].max():.1f} EUR/MWh")

    rd_all = df["residual_demand"].to_numpy()
    price_all = df["price"].to_numpy()
    quarter_all = df["quarter"].to_numpy()

    # -----------------------------------------------------------------------
    # 1. FIT GLOBAL CURVES (trained on all post-2019 data, for descriptive purposes)
    # -----------------------------------------------------------------------
    print("Fitting global curves …")
    curve_p50 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.50)
    curve_p80 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.80)
    curve_p90 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.90)
    curve_p50.fit(rd_all, price_all)
    curve_p80.fit(rd_all, price_all)
    curve_p90.fit(rd_all, price_all)

    q_curve_p50 = QuarterConditionedResidualPriceCurve(n_bins=N_BINS, quantile=0.50)
    q_curve_p80 = QuarterConditionedResidualPriceCurve(n_bins=N_BINS, quantile=0.80)
    q_curve_p50.fit(df, "residual_demand", "price", "quarter")
    q_curve_p80.fit(df, "residual_demand", "price", "quarter")

    # -----------------------------------------------------------------------
    # PLOT 1: Scatter with fitted median and p80 curves overlaid
    # -----------------------------------------------------------------------
    print("Plot 01 – scatter with curves …")
    fig, ax = plt.subplots(figsize=(10, 6))
    # Subsample for visibility
    rng = np.random.default_rng(42)
    idx_s = rng.choice(len(rd_all), min(8000, len(rd_all)), replace=False)
    ax.scatter(rd_all[idx_s] / 1e3, price_all[idx_s], alpha=0.1, s=5, color="steelblue", label="observations (8k sample)")
    # Curve overlay
    rd_grid = np.linspace(rd_all.min(), rd_all.max(), 200)
    ax.plot(rd_grid / 1e3, curve_p50.predict(rd_grid), lw=2, color="navy", label="global p50")
    ax.plot(rd_grid / 1e3, curve_p80.predict(rd_grid), lw=2, color="firebrick", label="global p80")
    ax.plot(rd_grid / 1e3, curve_p90.predict(rd_grid), lw=2, color="darkorange", linestyle="--", label="global p90")
    ax.set_xlabel("Residual demand (GW)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Residual demand vs price — post-2019 DE-LU")
    ax.legend()
    ax.set_ylim(-50, 400)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_scatter_with_curves.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # PLOT 2: Calibration by bin (actual median per bin vs curve prediction)
    # -----------------------------------------------------------------------
    print("Plot 02 – calibration by bin …")
    # Bin actual data into the same bins as the fitted curve
    bin_centers = curve_p50.bin_centers
    bin_prices_pred = curve_p50.bin_prices
    bin_labels = np.argmin(np.abs(bin_centers[None, :] - rd_all[:, None]), axis=1)
    actual_medians = np.array([
        np.median(price_all[bin_labels == i]) if np.any(bin_labels == i) else np.nan
        for i in range(len(bin_centers))
    ])
    actual_p80s = np.array([
        np.quantile(price_all[bin_labels == i], 0.80) if np.any(bin_labels == i) else np.nan
        for i in range(len(bin_centers))
    ])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(bin_centers / 1e3, actual_medians, "o-", color="navy", label="actual median per bin")
    ax.plot(bin_centers / 1e3, bin_prices_pred, "s--", color="steelblue", alpha=0.7, label="curve p50 prediction")
    ax.set_xlabel("Residual demand bin centre (GW)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Calibration: actual median vs p50 curve")
    ax.legend()

    ax = axes[1]
    ax.plot(bin_centers / 1e3, actual_p80s, "o-", color="firebrick", label="actual p80 per bin")
    ax.plot(bin_centers / 1e3, curve_p80.bin_prices, "s--", color="salmon", alpha=0.7, label="curve p80 prediction")
    ax.set_xlabel("Residual demand bin centre (GW)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_title("Calibration: actual p80 vs p80 curve")
    ax.legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_calibration_by_bin.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # PLOT 3: Actual vs synthetic price for a representative month
    # -----------------------------------------------------------------------
    print("Plot 03 – price trace (representative month) …")
    # Use January 2024 as representative month
    month_df = df.filter(
        (pl.col("ds").dt.year() == 2024) & (pl.col("ds").dt.month() == 1)
    ).sort("ds")
    if len(month_df) > 0:
        rd_month = month_df["residual_demand"].to_numpy()
        q_month = month_df["quarter"].to_numpy()
        p_actual = month_df["price"].to_numpy()
        p_curve_med = curve_p50.predict(rd_month)
        p_curve_p80 = curve_p80.predict(rd_month)
        p_curve_q50 = q_curve_p50.predict(rd_month, q_month)

        x = np.arange(len(p_actual))
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(x, p_actual, lw=1.2, alpha=0.8, color="black", label="actual price")
        ax.plot(x, p_curve_med, lw=1.2, color="navy", label="global p50 curve")
        ax.plot(x, p_curve_p80, lw=1.2, color="firebrick", label="global p80 curve")
        ax.plot(x, p_curve_q50, lw=1.2, color="seagreen", linestyle="--", label="quarter-p50 curve")
        ax.set_xlabel("Hour (January 2024)")
        ax.set_ylabel("Price (EUR/MWh)")
        ax.set_title("Actual vs synthetic price — January 2024")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "03_price_trace_representative_month.png", dpi=150)
        plt.close(fig)

    # -----------------------------------------------------------------------
    # PLOT 4: Tail error — top 5% residual-demand hours
    # -----------------------------------------------------------------------
    print("Plot 04 – tail error analysis …")
    top5_threshold = np.percentile(rd_all, 95)
    mask_tail = rd_all >= top5_threshold
    rd_tail = rd_all[mask_tail]
    price_tail = price_all[mask_tail]

    pred_tail_p50 = curve_p50.predict(rd_tail)
    pred_tail_p80 = curve_p80.predict(rd_tail)
    pred_tail_qp50 = q_curve_p50.predict(rd_tail, quarter_all[mask_tail])

    errors_p50 = price_tail - pred_tail_p50
    errors_p80 = price_tail - pred_tail_p80
    errors_qp50 = price_tail - pred_tail_qp50

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, errors, label, color in [
        (axes[0], errors_p50, "global p50", "navy"),
        (axes[1], errors_p80, "global p80", "firebrick"),
        (axes[2], errors_qp50, "quarter p50", "seagreen"),
    ]:
        ax.hist(errors, bins=40, color=color, alpha=0.7)
        ax.axvline(0, color="black", lw=1.5, linestyle="--")
        ax.axvline(np.mean(errors), color="red", lw=1.5, linestyle="-", label=f"bias={np.mean(errors):.1f}")
        ax.set_xlabel("Price error (EUR/MWh)")
        ax.set_title(f"Tail error — {label}\nMAE={np.mean(np.abs(errors)):.1f}")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Count")
    fig.suptitle("Tail error distribution — top 5% residual-demand hours")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_tail_error_top5pct.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # PLOT 5: Quarter curve comparison (4 curves on one plot)
    # -----------------------------------------------------------------------
    print("Plot 05 – quarter curve comparison …")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"Q1": "royalblue", "Q2": "seagreen", "Q3": "darkorange", "Q4": "firebrick"}
    linestyles_p50 = "-"
    linestyles_p80 = "--"

    ax0, ax1 = axes
    for q_label in ["Q1", "Q2", "Q3", "Q4"]:
        q_sub = df.filter(pl.col("quarter") == q_label)
        if len(q_sub) == 0:
            continue
        rd_q = q_sub["residual_demand"].to_numpy()
        rd_q_grid = np.linspace(rd_q.min(), rd_q.max(), 100)
        q_arr = np.full(100, q_label)
        p_p50 = q_curve_p50.predict(rd_q_grid, q_arr)
        p_p80 = q_curve_p80.predict(rd_q_grid, q_arr)
        ax0.plot(rd_q_grid / 1e3, p_p50, lw=2, color=colors[q_label], linestyle=linestyles_p50, label=q_label)
        ax1.plot(rd_q_grid / 1e3, p_p80, lw=2, color=colors[q_label], linestyle=linestyles_p80, label=q_label)

    for ax, title in [(ax0, "p50 curve per quarter"), (ax1, "p80 curve per quarter")]:
        ax.set_xlabel("Residual demand (GW)")
        ax.set_ylabel("Price (EUR/MWh)")
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_quarter_curve_comparison.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # PART A: Perfect-residual-demand synthesis metrics (actual rd → curve → price)
    # Use 3-fold time-series CV to avoid data leakage
    # -----------------------------------------------------------------------
    print("\n=== Part A: Perfect-residual-demand curve synthesis ===")
    splits = three_fold_splits(df, n_folds=3)
    results_a: list[dict] = []
    pnl_results: list[dict] = []

    for fold_idx, (train_df, test_df) in enumerate(splits):
        rd_train = train_df["residual_demand"].to_numpy()
        p_train = train_df["price"].to_numpy()
        q_train = train_df["quarter"].to_numpy()

        rd_test = test_df["residual_demand"].to_numpy()
        p_test = test_df["price"].to_numpy()
        q_test = test_df["quarter"].to_numpy()

        # Fit 4 curve variants
        c_global_p50 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.50)
        c_global_p80 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.80)
        c_global_p90 = ResidualPriceCurve(n_bins=N_BINS, quantile=0.90)
        c_quarter_p50 = QuarterConditionedResidualPriceCurve(n_bins=N_BINS, quantile=0.50)
        c_quarter_p80 = QuarterConditionedResidualPriceCurve(n_bins=N_BINS, quantile=0.80)

        c_global_p50.fit(rd_train, p_train)
        c_global_p80.fit(rd_train, p_train)
        c_global_p90.fit(rd_train, p_train)
        c_quarter_p50.fit(train_df, "residual_demand", "price", "quarter")
        c_quarter_p80.fit(train_df, "residual_demand", "price", "quarter")

        for variant_name, pred_fn in [
            ("global_p50", lambda rd, q: c_global_p50.predict(rd)),
            ("global_p80", lambda rd, q: c_global_p80.predict(rd)),
            ("global_p90", lambda rd, q: c_global_p90.predict(rd)),
            ("quarter_p50", lambda rd, q: c_quarter_p50.predict(rd, q)),
            ("quarter_p80", lambda rd, q: c_quarter_p80.predict(rd, q)),
        ]:
            p_pred = pred_fn(rd_test, q_test)
            m = compute_metrics(p_test, p_pred)
            m["fold"] = fold_idx + 1
            m["variant"] = variant_name
            m["n"] = len(p_test)
            results_a.append(m)

            # PnL (3 folds is fast enough)
            pnl = simulated_trading_pnl(p_test, p_pred)
            oracle_pnl = simulated_trading_pnl(p_test, p_test)
            capture = 100.0 * pnl / oracle_pnl if oracle_pnl > 0 else 0.0
            pnl_results.append({
                "fold": fold_idx + 1,
                "variant": variant_name,
                "pnl_eur": round(pnl, 3),
                "oracle_pnl_eur": round(oracle_pnl, 3),
                "pnl_capture": round(capture, 2),
            })

    results_a_df = pl.DataFrame(results_a)
    pnl_df = pl.DataFrame(pnl_results)

    print("\nPart A — price WAPE by variant (3-fold avg):")
    agg_a = results_a_df.group_by("variant").agg(
        pl.col("wape").mean().alias("wape_mean"),
        pl.col("mae").mean().alias("mae_mean"),
        pl.col("bias").mean().alias("bias_mean"),
    ).sort("wape_mean")
    print(agg_a)

    print("\nPart A — PnL capture by variant (3-fold avg):")
    agg_pnl = pnl_df.group_by("variant").agg(
        pl.col("pnl_capture").mean().alias("pnl_capture_mean"),
        pl.col("pnl_eur").sum().alias("pnl_eur_total"),
    ).sort("pnl_capture_mean", descending=True)
    print(agg_pnl)

    results_a_df.write_csv(OUT_DIR / "cv_price_metrics.csv")
    pnl_df.write_csv(OUT_DIR / "cv_pnl_results.csv")

    # -----------------------------------------------------------------------
    # PART B: Compound error — iter09 forecast residual demand → curve
    # -----------------------------------------------------------------------
    print("\n=== Part B: Compound error (iter09 forecast residual demand → curve) ===")
    iter09_pf = load_iter09_perfect_input()
    iter09_fc = pl.read_parquet(ITER09_DIR / "price_forecasts.parquet").filter(
        pl.col("variant") == "forecast_primary"
    )

    iter09_rd_actual = iter09_pf["residual_demand_mw"].to_numpy()
    iter09_p_actual = iter09_pf["actual_price"].to_numpy()
    iter09_rd_forecast = iter09_fc["residual_demand_mw"].to_numpy()
    iter09_p_actual_b = iter09_fc["actual_price"].to_numpy()

    # Add quarter from ds
    iter09_pf_q = add_quarter_column(iter09_pf, ts_col="ds")
    iter09_fc_q = add_quarter_column(iter09_fc, ts_col="ds")
    q_actual = iter09_pf_q["quarter"].to_numpy()
    q_forecast = iter09_fc_q["quarter"].to_numpy()

    # Use globally-fitted curve (all post-2019 data, no leakage concern for description)
    pred_b_actual_rd = curve_p50.predict(iter09_rd_actual)
    pred_b_forecast_rd = curve_p50.predict(iter09_rd_forecast)
    pred_b_quarter_rd = q_curve_p50.predict(iter09_rd_actual, q_actual)

    m_b_actual = compute_metrics(iter09_p_actual, pred_b_actual_rd)
    m_b_forecast = compute_metrics(iter09_p_actual_b, pred_b_forecast_rd)
    m_b_quarter = compute_metrics(iter09_p_actual, pred_b_quarter_rd)

    print(f"  perfect_rd → global_p50 curve:  WAPE={m_b_actual['wape']:.2f}%  MAE={m_b_actual['mae']:.2f}  bias={m_b_actual['bias']:.2f}")
    print(f"  forecast_rd → global_p50 curve: WAPE={m_b_forecast['wape']:.2f}%  MAE={m_b_forecast['mae']:.2f}  bias={m_b_forecast['bias']:.2f}")
    print(f"  perfect_rd → quarter_p50 curve: WAPE={m_b_quarter['wape']:.2f}%  MAE={m_b_quarter['mae']:.2f}  bias={m_b_quarter['bias']:.2f}")
    print(f"  [Reference] supply-stack (iter08 post2019): WAPE={SUPPLY_STACK_WAPE_POST2019:.2f}%")
    print(f"  [Reference] supply-stack (iter09 perfect_input): WAPE=27.49%")

    part_b = pl.DataFrame([
        {"source": "curve_global_p50_perfect_rd", **m_b_actual},
        {"source": "curve_global_p50_forecast_rd", **m_b_forecast},
        {"source": "curve_quarter_p50_perfect_rd", **m_b_quarter},
        {"source": "supply_stack_iter08_post2019", "wape": SUPPLY_STACK_WAPE_POST2019, "mae": None, "bias": None},
        {"source": "supply_stack_iter09_perfect_input", "wape": 27.49, "mae": None, "bias": None},
    ])
    part_b.write_csv(OUT_DIR / "part_b_compound_metrics.csv")
    print("\nPart B summary:")
    print(part_b)

    # -----------------------------------------------------------------------
    # PLOT 6: Per-fold PnL comparison: curve vs supply-stack
    # -----------------------------------------------------------------------
    print("\nPlot 06 – PnL comparison …")
    # Iter09 supply-stack perfect_input PnL per fold (from iter09 results)
    iter09_metrics = pl.read_csv(ITER09_DIR / "metrics_by_fold.csv")
    ss_perfect = iter09_metrics.filter(pl.col("variant") == "perfect_input")
    ss_forecast = iter09_metrics.filter(pl.col("variant") == "forecast_primary")

    # We have 3-fold curve PnL from Part A
    curve_fold_pnl = pnl_df.filter(pl.col("variant") == "global_p50").sort("fold")
    curve_quarter_fold_pnl = pnl_df.filter(pl.col("variant") == "quarter_p50").sort("fold")

    # Use the first 3 folds from iter09 for comparison
    ss_perf_pnl = ss_perfect.sort("fold")["pnl_eur"].to_numpy()[:3]
    ss_fore_pnl = ss_forecast.sort("fold")["pnl_eur"].to_numpy()[:3]
    curve_pnl_vals = curve_fold_pnl["pnl_eur"].to_numpy()
    curve_q_pnl_vals = curve_quarter_fold_pnl["pnl_eur"].to_numpy()

    folds = np.arange(1, min(len(ss_perf_pnl), len(curve_pnl_vals)) + 1)
    n_folds_plot = len(folds)
    ss_perf_pnl = ss_perf_pnl[:n_folds_plot]
    ss_fore_pnl = ss_fore_pnl[:n_folds_plot]

    x = np.arange(n_folds_plot)
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * width, ss_perf_pnl, width, label="supply-stack perfect input", color="steelblue", alpha=0.8)
    ax.bar(x - 0.5 * width, ss_fore_pnl, width, label="supply-stack forecast input", color="dodgerblue", alpha=0.8)
    ax.bar(x + 0.5 * width, curve_pnl_vals, width, label="residual-curve global p50 (actual rd)", color="seagreen", alpha=0.8)
    ax.bar(x + 1.5 * width, curve_q_pnl_vals, width, label="residual-curve quarter p50 (actual rd)", color="darkgreen", alpha=0.8)
    ax.set_xlabel("Fold")
    ax.set_ylabel("PnL (EUR)")
    ax.set_title("Per-fold PnL: residual-demand curve vs supply-stack synthesiser\n(3-fold subset; curve uses actual residual demand)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i+1}" for i in range(n_folds_plot)])
    ax.legend(fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_pnl_comparison.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Summary statistics table
    # -----------------------------------------------------------------------
    print("\n=== Summary ===")
    agg_a_dict = {row["variant"]: row for row in agg_a.iter_rows(named=True)}
    agg_pnl_dict = {row["variant"]: row for row in agg_pnl.iter_rows(named=True)}

    print(f"{'Variant':<25} {'WAPE%':>8} {'MAE':>8} {'PnL cap%':>10}")
    print("-" * 55)
    for v in ["global_p50", "global_p80", "global_p90", "quarter_p50", "quarter_p80"]:
        if v in agg_a_dict and v in agg_pnl_dict:
            w = agg_a_dict[v]["wape_mean"]
            m_val = agg_a_dict[v]["mae_mean"]
            c = agg_pnl_dict[v]["pnl_capture_mean"]
            print(f"{v:<25} {w:>8.2f} {m_val:>8.2f} {c:>10.2f}")
    print(f"\n[Ref] supply-stack iter08 (post2019):  WAPE={SUPPLY_STACK_WAPE_POST2019:.2f}%")
    print(f"[Ref] supply-stack iter09 perfect_input: WAPE=27.49%, PnL capture=51.42%")
    print(f"[Ref] supply-stack iter09 forecast:      WAPE=54.18%, PnL capture=21.39%")
    print(f"[Ref] locked baseline PnL capture:       {LOCKED_BASELINE_CAPTURE:.2f}%")

    # -----------------------------------------------------------------------
    # Write text summary
    # -----------------------------------------------------------------------
    best_wape = agg_a.sort("wape_mean")[0]["variant"][0]
    best_pnl_cap = agg_pnl.sort("pnl_capture_mean", descending=True)[0]

    summary_lines = [
        "Residual-Demand-to-Price Curve POC",
        "===================================",
        "",
        f"Post-2019 DE-LU rows used: {len(df):,}",
        f"N bins: {N_BINS}",
        f"CV: 3-fold expanding window",
        "",
        "Part A — Perfect-residual-demand synthesis (3-fold CV):",
        agg_a.to_pandas().to_string(index=False),
        "",
        "Part A — PnL by variant (3-fold CV):",
        agg_pnl.to_pandas().to_string(index=False),
        "",
        "Part B — compound error (iter09 fold subsets):",
        part_b.to_pandas().to_string(index=False),
        "",
        "References:",
        f"  supply-stack iter08 (post2019): WAPE={SUPPLY_STACK_WAPE_POST2019:.2f}%",
        "  supply-stack iter09 perfect_input: WAPE=27.49%, PnL capture=51.42%",
        "  supply-stack iter09 forecast: WAPE=54.18%, PnL capture=21.39%",
        f"  locked baseline PnL capture: {LOCKED_BASELINE_CAPTURE:.2f}%",
        "",
        "Plots saved:",
    ] + [f"  {p.name}" for p in sorted(PLOTS_DIR.iterdir())]

    (OUT_DIR / "summary.txt").write_text("\n".join(summary_lines))
    print(f"\nOutputs in: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
