"""
Iter 2 — Censoring diagnostic + per-plant-type empirical bid price.

Outputs (written to experiments/results/merit_order_iter02_censoring_diagnostic/{ts}/):
  censoring_classification.csv   — Pearson r and CENSORED/UNCENSORED/ANTI_CORRELATED label per plant
  empirical_bid_prices.csv       — median price when plant is near-marginal, per plant
  comparison_table.csv           — empirical bid price vs LCOE range from price_ranking.csv
  plot_censoring_correlation.png — bar chart of Pearson r, sorted, coloured by classification
  plot_empirical_vs_lcoe.png     — scatter: empirical bid price vs LCOE midpoint

Data filters:
  - All analyses use >= 2019 data only (pre-2019 capacity data is unreliable; see iter 1 findings)
  - Nuclear treated separately: expected correlation ~0 in pre-2023 window only
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

# Make sure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import polars as pl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from energy_trading.merit_order.plant_taxonomy import (
    RENEWABLES_UNCENSORED,
    DISPATCHABLE_FOSSILS,
    FLEXIBLE,
    NUCLEAR,
    NUCLEAR_CUTOFF,
    gen_to_cap,
    ALL_PLANT_TYPES,
)
from energy_trading.analysis.censoring_diagnostics import (
    compute_censoring_correlation,
    classify_censoring,
    compute_all_censoring_correlations,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
PRICE_RANKING_CSV = Path(__file__).parent.parent / "data/assumptions/price_ranking.csv"
POST_2019_CUTOFF = "2019-01-01"
NUCLEAR_CUTOFF_DATE = NUCLEAR_CUTOFF  # "2023-04-15"

# Merit-order taxonomy used to identify the "most expensive dispatched plant"
# Order: cheapest first. Plants at the END of this list are the most expensive.
MERIT_ORDER = [
    # Renewables at ~0 EUR/MWh
    "gen_solar",
    "gen_wind_onshore",
    "gen_wind_offshore",
    "gen_hydro_run_of_river",
    "gen_geothermal",
    "gen_other_renewable",
    "gen_waste",
    "gen_biomass",
    # Nuclear (when operating)
    "gen_nuclear",
    # Dispatchable fossils — cheapest to most expensive
    "gen_lignite",
    "gen_hard_coal",
    "gen_coal_gas",
    "gen_fossil_gas",
    "gen_oil",
]

# Threshold below which a plant is considered "at zero" in an hour
DISPATCH_THRESHOLD_FRAC = 0.05  # gen_X > 5% of cap_X means "dispatching"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(parquet_path: Path) -> pl.DataFrame:
    """Load parquet and filter to post-2019 data."""
    df = pl.read_parquet(parquet_path)
    # Ensure timestamp is datetime
    if "timestamp" in df.columns:
        time_col = "timestamp"
    else:
        # Identify the datetime column
        time_col = next(c for c in df.columns if "time" in c.lower() or "date" in c.lower())

    df = df.with_columns(pl.col(time_col).cast(pl.Datetime))
    df = df.filter(pl.col(time_col) >= pl.lit(POST_2019_CUTOFF).str.to_datetime())
    return df


def compute_empirical_bid_prices(
    df: pl.DataFrame,
    plant_cols: list[str],
    merit_order: list[str],
) -> dict[str, dict]:
    """Compute empirical bid price for each plant using the marginal proxy.

    For plant X:
      - hours where gen_X > 0.05 * cap_X  (plant is dispatching)
      - AND it is one of the more expensive dispatched plants (all plants ABOVE X in the
        merit order are near zero OR at their cap, i.e. fully committed)
    Median price in those hours is the empirical bid price.

    Returns dict: plant -> {n_hours, median_price, p25_price, p75_price}
    """
    results = {}

    for gen_col in plant_cols:
        cap_col = gen_to_cap(gen_col)
        if gen_col not in df.columns or cap_col not in df.columns:
            results[gen_col] = {"n_hours": 0, "median_price": float("nan"),
                                "p25_price": float("nan"), "p75_price": float("nan")}
            continue

        # Position of this plant in merit order
        if gen_col not in merit_order:
            results[gen_col] = {"n_hours": 0, "median_price": float("nan"),
                                "p25_price": float("nan"), "p75_price": float("nan")}
            continue

        plant_rank = merit_order.index(gen_col)
        # Plants ABOVE this plant in cost order (i.e. later in merit_order list — MORE expensive)
        # We want: all plants MORE expensive than X are either not dispatching OR at full cap
        more_expensive_plants = merit_order[plant_rank + 1:]

        # Build mask: plant X is dispatching
        sub = df.drop_nulls(subset=[gen_col, cap_col, "price"])
        mask_dispatching = (pl.col(gen_col) > DISPATCH_THRESHOLD_FRAC * pl.col(cap_col))

        # For each more-expensive plant: either gen=0 or gen≈cap
        near_zero_or_at_cap_conditions = []
        for pricier_plant in more_expensive_plants:
            pricier_cap = gen_to_cap(pricier_plant)
            if pricier_plant not in df.columns or pricier_cap not in df.columns:
                continue
            # "Not much more expensive generation than X" means:
            # pricier plant gen is near zero (< 5% cap) OR near full cap (> 85% cap)
            near_zero_or_at_cap_conditions.append(
                (
                    (pl.col(pricier_plant) < DISPATCH_THRESHOLD_FRAC * pl.col(pricier_cap))
                    | (pl.col(pricier_plant) > 0.85 * pl.col(pricier_cap))
                )
            )

        # Apply all conditions
        filtered = sub.filter(mask_dispatching)

        if near_zero_or_at_cap_conditions:
            combined_cond = near_zero_or_at_cap_conditions[0]
            for cond in near_zero_or_at_cap_conditions[1:]:
                combined_cond = combined_cond & cond
            # Drop pricier plant columns that might be missing
            available_cols = [c for c in [gen_col, cap_col, "price"] +
                              [p for p in more_expensive_plants if p in df.columns] +
                              [gen_to_cap(p) for p in more_expensive_plants if gen_to_cap(p) in df.columns]
                              if c in filtered.columns]
            filtered_for_marginal = filtered.select(available_cols).drop_nulls()
            try:
                filtered_marginal = filtered_for_marginal.filter(combined_cond)
            except Exception:
                filtered_marginal = filtered_for_marginal
        else:
            # Cheapest plant (no one more expensive) — just use the dispatching hours
            filtered_marginal = filtered

        n = len(filtered_marginal)
        if n < 10:
            results[gen_col] = {"n_hours": n, "median_price": float("nan"),
                                "p25_price": float("nan"), "p75_price": float("nan")}
            continue

        prices = filtered_marginal["price"].to_numpy()
        results[gen_col] = {
            "n_hours": int(n),
            "median_price": float(np.median(prices)),
            "p25_price": float(np.percentile(prices, 25)),
            "p75_price": float(np.percentile(prices, 75)),
        }

    return results


def parse_lcoe_range(lcoe_str: str) -> tuple[float, float]:
    """Parse LCOE string like '4.0 – 11.0' into (lo, hi) in EUR/MWh (×10 to convert ct/kWh)."""
    lcoe_str = lcoe_str.strip().replace(",", ".")
    # Remove trailing text like "+", "N/A", "Variable"
    if "N/A" in lcoe_str or "Variable" in lcoe_str:
        return float("nan"), float("nan")
    # Remove trailing + if present
    lcoe_str = lcoe_str.rstrip("+").strip()
    # Split on dash variants
    for sep in ["–", "-", "—"]:
        if sep in lcoe_str:
            parts = lcoe_str.split(sep)
            try:
                lo = float(parts[0].strip()) * 10  # ct/kWh -> EUR/MWh
                hi = float(parts[1].strip()) * 10
                return lo, hi
            except (ValueError, IndexError):
                pass
    # Single value
    try:
        v = float(lcoe_str) * 10
        return v, v
    except ValueError:
        return float("nan"), float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(__file__).parent / "results" / "merit_order_iter02_censoring_diagnostic" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {out_dir}")
    print(f"Loading data from {PARQUET_PATH} ...")
    df = load_data(PARQUET_PATH)
    print(f"Post-2019 rows: {len(df):,}  columns: {len(df.columns)}")

    # -----------------------------------------------------------------------
    # Step 1: Censoring correlation for all gen_* plants
    # -----------------------------------------------------------------------
    print("\n--- Step 1: Censoring correlations ---")

    # Plants to analyse: renewables + fossils + nuclear (nuclear: post-2019, pre-2023-04-15 window)
    analysis_plants = RENEWABLES_UNCENSORED + DISPATCHABLE_FOSSILS + NUCLEAR

    # For nuclear: use only the pre-cutoff window where it was actually operating
    df_pre_nuclear = df.filter(
        pl.col("timestamp") < pl.lit(NUCLEAR_CUTOFF_DATE).str.to_datetime()
    )
    nuclear_r = compute_censoring_correlation(df_pre_nuclear, "gen_nuclear", "cap_nuclear", "price")
    nuclear_cls = classify_censoring(nuclear_r)
    print(f"  gen_nuclear (pre-cutoff, {len(df_pre_nuclear):,} rows): r={nuclear_r:.3f}  [{nuclear_cls}]")

    # All other plants: use full post-2019 df
    non_nuclear_plants = RENEWABLES_UNCENSORED + DISPATCHABLE_FOSSILS
    corr_df = compute_all_censoring_correlations(df, non_nuclear_plants, "price", threshold=0.15)

    # Add nuclear row
    nuclear_row = pl.DataFrame([{"plant": "gen_nuclear", "r": nuclear_r, "classification": nuclear_cls}])
    corr_df = pl.concat([corr_df, nuclear_row])

    print("\nCensoring classification (sorted by r desc):")
    print(corr_df.to_pandas().to_string(index=False))

    corr_df.write_csv(out_dir / "censoring_classification.csv")
    print(f"\nSaved: censoring_classification.csv ({len(corr_df)} rows)")

    # -----------------------------------------------------------------------
    # Step 2: Empirical bid prices
    # -----------------------------------------------------------------------
    print("\n--- Step 2: Empirical bid prices ---")

    bid_results = compute_empirical_bid_prices(df, analysis_plants, MERIT_ORDER)

    bid_rows = []
    for plant, vals in bid_results.items():
        bid_rows.append({
            "plant": plant,
            "n_marginal_hours": vals["n_hours"],
            "empirical_bid_price_p50": vals["median_price"],
            "empirical_bid_price_p25": vals["p25_price"],
            "empirical_bid_price_p75": vals["p75_price"],
        })
    bid_df = pl.DataFrame(bid_rows).sort("empirical_bid_price_p50", descending=False, nulls_last=True)

    print("\nEmpirical bid prices (EUR/MWh):")
    print(bid_df.to_pandas().to_string(index=False))

    bid_df.write_csv(out_dir / "empirical_bid_prices.csv")
    print(f"\nSaved: empirical_bid_prices.csv")

    # -----------------------------------------------------------------------
    # Step 3: Comparison table — empirical bid price vs LCOE
    # -----------------------------------------------------------------------
    print("\n--- Step 3: Comparison vs LCOE ---")

    # Load price_ranking.csv
    ranking_df = pl.read_csv(PRICE_RANKING_CSV)
    print(f"Loaded price_ranking.csv: {len(ranking_df)} rows")

    # Build mapping: dataset field -> LCOE range string
    # The CSV has "Dataset Field(s)" which may contain multiple comma-separated gen_ columns
    field_to_lcoe: dict[str, str] = {}
    for row in ranking_df.to_dicts():
        fields_str = row.get("Dataset Field(s)", "")
        lcoe_str = row.get("Estimated LCOE (€-Cent / kWh)", "")
        for f in fields_str.split(","):
            f = f.strip()
            if f:
                field_to_lcoe[f] = str(lcoe_str)

    comparison_rows = []
    for row in bid_df.to_dicts():
        plant = row["plant"]
        emp_price = row["empirical_bid_price_p50"]
        lcoe_str = field_to_lcoe.get(plant, "N/A")
        lcoe_lo, lcoe_hi = parse_lcoe_range(lcoe_str)
        lcoe_mid = (lcoe_lo + lcoe_hi) / 2 if not (float("nan") in [lcoe_lo, lcoe_hi]) else float("nan")

        # Is empirical price within LCOE range?
        if not any(float("nan") == v for v in [emp_price, lcoe_lo, lcoe_hi]):
            within_range = lcoe_lo <= emp_price <= lcoe_hi
            delta = emp_price - lcoe_mid
        else:
            within_range = None
            delta = float("nan")

        comparison_rows.append({
            "plant": plant,
            "empirical_bid_p50_eur_mwh": emp_price,
            "lcoe_lo_eur_mwh": lcoe_lo,
            "lcoe_hi_eur_mwh": lcoe_hi,
            "lcoe_mid_eur_mwh": lcoe_mid,
            "delta_emp_minus_lcoe_mid": delta,
            "within_lcoe_range": within_range,
            "n_marginal_hours": row["n_marginal_hours"],
        })

    comp_df = pl.DataFrame(comparison_rows)
    print("\nComparison table (empirical bid price vs LCOE):")
    print(comp_df.to_pandas().to_string(index=False))

    comp_df.write_csv(out_dir / "comparison_table.csv")
    print(f"\nSaved: comparison_table.csv")

    # -----------------------------------------------------------------------
    # Step 4: Plots
    # -----------------------------------------------------------------------
    print("\n--- Step 4: Plots ---")

    # -- Plot 1: Correlation bar chart --
    corr_plot_df = corr_df.sort("r", descending=False)
    plants_sorted = corr_plot_df["plant"].to_list()
    r_vals = corr_plot_df["r"].to_list()
    cls_vals = corr_plot_df["classification"].to_list()

    color_map = {
        "CENSORED": "#d62728",
        "UNCENSORED": "#2ca02c",
        "ANTI_CORRELATED": "#1f77b4",
        "UNKNOWN": "#7f7f7f",
    }
    colors = [color_map.get(c, "#7f7f7f") for c in cls_vals]
    labels_clean = [p.replace("gen_", "") for p in plants_sorted]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(labels_clean, r_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(x=0.15, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="threshold ±0.15")
    ax.axvline(x=-0.15, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(x=0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("Pearson r (utilisation rate vs price)", fontsize=11)
    ax.set_title("Censoring Classification: gen/cap utilisation vs price correlation\n(post-2019, DE-LU market)", fontsize=12)

    # Legend patches
    legend_handles = [mpatches.Patch(color=c, label=l) for l, c in color_map.items() if l != "UNKNOWN"]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)

    plt.tight_layout()
    plot1_path = out_dir / "plot_censoring_correlation.png"
    plt.savefig(plot1_path, dpi=150)
    plt.close()
    print(f"Saved: plot_censoring_correlation.png")

    # -- Plot 2: Empirical bid price vs LCOE scatter --
    fig2, ax2 = plt.subplots(figsize=(10, 7))

    # Filter to plants with both empirical price and LCOE available
    valid_comp = comp_df.filter(
        pl.col("empirical_bid_p50_eur_mwh").is_not_nan()
        & pl.col("lcoe_mid_eur_mwh").is_not_nan()
    )

    x_lcoe = valid_comp["lcoe_mid_eur_mwh"].to_list()
    y_emp = valid_comp["empirical_bid_p50_eur_mwh"].to_list()
    labels_comp = [p.replace("gen_", "") for p in valid_comp["plant"].to_list()]

    # Scatter
    ax2.scatter(x_lcoe, y_emp, s=60, color="#1f77b4", zorder=3)
    for xi, yi, li in zip(x_lcoe, y_emp, labels_comp):
        ax2.annotate(li, (xi, yi), textcoords="offset points", xytext=(5, 3), fontsize=8, alpha=0.85)

    # 45-degree line (perfect match)
    all_vals = x_lcoe + y_emp
    mn, mx = min(all_vals) - 5, max(all_vals) + 15
    ax2.plot([mn, mx], [mn, mx], "k--", linewidth=0.8, alpha=0.5, label="1:1 line (emp = LCOE mid)")
    ax2.set_xlim(mn, mx)
    ax2.set_ylim(mn, mx)

    ax2.set_xlabel("LCOE midpoint (EUR/MWh)", fontsize=11)
    ax2.set_ylabel("Empirical bid price P50 (EUR/MWh)", fontsize=11)
    ax2.set_title("Empirical Bid Price vs LCOE Midpoint by Plant Type\n(post-2019 marginal-plant proxy)", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot2_path = out_dir / "plot_empirical_vs_lcoe.png"
    plt.savefig(plot2_path, dpi=150)
    plt.close()
    print(f"Saved: plot_empirical_vs_lcoe.png")

    # -----------------------------------------------------------------------
    # Step 5: Print summary for documentation
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Censoring classification counts
    cls_counts = corr_df.group_by("classification").agg(pl.len().alias("count"))
    print("\nClassification counts:")
    for row in cls_counts.to_dicts():
        print(f"  {row['classification']}: {row['count']}")

    print("\nCensored plants (r > 0.15):")
    censored = corr_df.filter(pl.col("classification") == "CENSORED")
    for row in censored.sort("r", descending=True).to_dicts():
        print(f"  {row['plant']:30s}  r={row['r']:.3f}")

    print("\nUncensored/Anti-correlated (|r| <= 0.15 or r < -0.15):")
    uncensored = corr_df.filter(pl.col("classification") != "CENSORED")
    for row in uncensored.sort("r", descending=False).to_dicts():
        print(f"  {row['plant']:30s}  r={row['r']:.3f}  [{row['classification']}]")

    print("\nEmpirical bid prices vs LCOE (plants with both values):")
    for row in comp_df.filter(
        pl.col("empirical_bid_p50_eur_mwh").is_not_nan()
        & pl.col("lcoe_mid_eur_mwh").is_not_nan()
    ).sort("empirical_bid_p50_eur_mwh").to_dicts():
        delta = row["delta_emp_minus_lcoe_mid"]
        within = row["within_lcoe_range"]
        delta_str = f"+{delta:.1f}" if delta >= 0 else f"{delta:.1f}"
        within_str = "✓" if within else "✗"
        print(f"  {row['plant']:30s}  emp={row['empirical_bid_p50_eur_mwh']:.1f}  "
              f"lcoe_mid={row['lcoe_mid_eur_mwh']:.1f}  delta={delta_str}  within_range={within_str}")

    print(f"\nAll outputs in: {out_dir}")
    print("Done.")

    # Write summary text
    summary_lines = []
    summary_lines.append("Iter 2 — Censoring Diagnostic + Empirical Bid Prices\n")
    summary_lines.append(f"Data: post-2019 DE-LU market data ({len(df):,} rows)\n\n")

    summary_lines.append("CENSORING CLASSIFICATION\n")
    for row in corr_df.sort("r", descending=True).to_dicts():
        summary_lines.append(f"  {row['plant']:30s}  r={row['r']:.3f}  [{row['classification']}]\n")

    summary_lines.append("\nEMPIRICAL BID PRICES vs LCOE\n")
    for row in comp_df.sort("empirical_bid_p50_eur_mwh", nulls_last=True).to_dicts():
        emp = row["empirical_bid_p50_eur_mwh"]
        lcoe_lo = row["lcoe_lo_eur_mwh"]
        lcoe_hi = row["lcoe_hi_eur_mwh"]
        emp_str = f"{emp:.1f}" if not (isinstance(emp, float) and float("nan") == emp) else "N/A"
        lcoe_str = (f"{lcoe_lo:.0f}–{lcoe_hi:.0f}"
                    if not any(isinstance(v, float) and float("nan") == v for v in [lcoe_lo, lcoe_hi])
                    else "N/A")
        summary_lines.append(f"  {row['plant']:30s}  empirical={emp_str} EUR/MWh  lcoe={lcoe_str} EUR/MWh  n={row['n_marginal_hours']}\n")

    with open(out_dir / "summary.txt", "w") as f:
        f.writelines(summary_lines)

    print(f"Saved: summary.txt")
    return str(out_dir)


if __name__ == "__main__":
    main()
