"""Figures for docs/benchmark.md from a run of examples/run_benchmark.py.

    .venv/bin/python examples/plot_benchmark.py data/benchmark/canonical_2024-10_2025-09
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from energy_trading.evaluation.day_ahead_backtest import paired_bootstrap_diff

OUT_DIR = Path("docs/figures/benchmark")

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
MUTED = "#b8b8b8"
# Categorical slots 1-3 of the reference palette (validated: CVD and normal-vision separation pass).
SERIES = {
    "naive_similar_day": "#257de0",
    "xgboost": "#f47230",
    "naive_daily": "#00b894",
}
LABELS = {
    "naive_similar_day": "Similar-day naive",
    "naive_daily": "Yesterday's prices",
    "naive_weekly": "Last week's prices",
    "xgboost": "XGBoost",
    "xgboost_residload": "XGBoost + residual load",
    "xgboost_combined": "XGBoost q0.8 + tail weights",
    "mstl": "MSTL",
}


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _month_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def _title(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="semibold", pad=24)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")


def cumulative_shortfall(folds: pl.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    _style(ax)
    ends = []
    keys = folds["model_key"].unique().to_list()
    for key in sorted(keys, key=lambda k: k in SERIES):  # grey lines first, highlighted on top
        m = folds.filter(pl.col("model_key") == key).sort("delivery_day")
        shortfall = (m["oracle_pnl_eur"] - m["pnl_eur"]).cum_sum() / 1000
        color = SERIES.get(key, MUTED)
        width = 2.0 if key in SERIES else 1.2
        ax.plot(m["delivery_day"], shortfall, color=color, linewidth=width, label=LABELS[key] if key in SERIES else None)
        ends.append((float(shortfall[-1]), key, color))

    # Direct labels at the right edge, nudged apart so they do not collide.
    ends.sort()
    placed: list[float] = []
    edge = blended_transform_factory(ax.transAxes, ax.transData)
    for value, key, _color in ends:
        y = max(value, placed[-1] + 0.75) if placed else value
        placed.append(y)
        ax.text(1.01, y, LABELS[key], transform=edge, va="center", fontsize=8.5,
                color=TEXT if key in SERIES else TEXT_2)
    ax.set_ylabel("PnL left on the table (kEUR, cumulative)", color=TEXT_2, fontsize=9)
    ax.set_xlim(folds["delivery_day"].min(), folds["delivery_day"].max())
    ax.set_ylim(0, max(placed) + 0.8)
    _month_axis(ax)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(TEXT)
    _title(ax, "Shortfall against perfect foresight", "Oracle minus realised MILP PnL, 2 MWh / 1 MW battery, DE-LU day-ahead, Oct 2024 to Sep 2025. Lower is better.")
    fig.subplots_adjust(left=0.08, right=0.78, top=0.85, bottom=0.1)
    fig.savefig(OUT_DIR / "cumulative_shortfall.png", dpi=160)
    plt.close(fig)


def monthly_capture(folds: pl.DataFrame) -> None:
    keys = ["naive_similar_day", "xgboost"]
    monthly = (
        folds.filter(pl.col("model_key").is_in(keys))
        .with_columns(pl.col("delivery_day").dt.truncate("1mo").alias("month"))
        .group_by("model_key", "month")
        .agg((pl.col("pnl_eur").sum() / pl.col("oracle_pnl_eur").sum() * 100).alias("capture"))
        .sort("month")
    )
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    _style(ax)
    for key in keys:
        m = monthly.filter(pl.col("model_key") == key)
        ax.plot(m["month"], m["capture"], color=SERIES[key], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABELS[key])
        ax.annotate(LABELS[key], xy=(m["month"][-1], m["capture"][-1]), xytext=(8, 6 if key == "xgboost" else -10),
                    textcoords="offset points", fontsize=8.5, color=TEXT, va="center")
    ax.set_ylabel("Capture (% of oracle PnL)", color=TEXT_2, fontsize=9)
    ax.set_ylim(50, 100)
    _month_axis(ax)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(TEXT)
    _title(ax, "Capture by month", "Both models capture less in winter, and XGBoost falls further than the naive forecast.")
    fig.subplots_adjust(left=0.08, right=0.84, top=0.84, bottom=0.1)
    fig.savefig(OUT_DIR / "monthly_capture.png", dpi=160)
    plt.close(fig)


def paired_differences(summary: pl.DataFrame) -> None:
    s = summary.filter(pl.col("vs_baseline_eur_per_day").is_not_null()).sort("vs_baseline_eur_per_day")
    fig, ax = plt.subplots(figsize=(9, 3.8), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = range(s.height)
    ax.axvline(0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.hlines(y, s["vs_baseline_lo"], s["vs_baseline_hi"], color=SERIES["naive_similar_day"], linewidth=2)
    ax.plot(s["vs_baseline_eur_per_day"], y, "o", color=SERIES["naive_similar_day"], markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
    for i, r in enumerate(s.iter_rows(named=True)):
        ax.text(max(r["vs_baseline_hi"], 0) + 0.4, i, f"{r['vs_baseline_eur_per_day']:+.1f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(list(y), [LABELS[k] for k in s["model_key"]], color=TEXT, fontsize=9)
    ax.set_xlabel("Mean daily PnL difference vs similar-day naive (EUR/day, 95% paired bootstrap CI)", color=TEXT_2, fontsize=9)
    _title(ax, "No model beats the similar-day naive forecast", "Paired by day over 365 days. Points right of the dashed line would beat the baseline.")
    fig.subplots_adjust(left=0.24, right=0.97, top=0.82, bottom=0.16)
    fig.savefig(OUT_DIR / "paired_differences.png", dpi=160)
    plt.close(fig)


def daily_distribution(summary: pl.DataFrame) -> None:
    s = summary.sort("mean")
    color = SERIES["naive_similar_day"]
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for i, r in enumerate(s.iter_rows(named=True)):
        ax.hlines(i, r["p5"], r["p95"], color=color, linewidth=1.2)
        ax.hlines(i, r["p25"], r["p75"], color=color, linewidth=7, alpha=0.35)
        ax.vlines(r["p50"], i - 0.22, i + 0.22, color=color, linewidth=2)
        ax.plot(r["mean"], i, "o", color=TEXT, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1)
        ax.text(r["p95"] + 8, i, f"mean {r['mean']:.0f}, p50 {r['p50']:.0f}, p5 {r['p5']:.0f}", va="center",
                fontsize=8, color=TEXT_2)
    ax.axvline(0, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(range(s.height), [LABELS[k] for k in s["model_key"]], color=TEXT, fontsize=9)
    ax.set_xlim(-40, 700)
    ax.set_xlabel("Realised PnL per day (EUR)", color=TEXT_2, fontsize=9)
    handles = [
        Line2D([], [], color=color, linewidth=1.2, label="5th to 95th percentile"),
        Line2D([], [], color=color, linewidth=7, alpha=0.35, label="25th to 75th percentile"),
        Line2D([], [], color=color, linewidth=0, marker="|", markersize=10, markeredgewidth=2, label="median"),
        Line2D([], [], color=TEXT, linewidth=0, marker="o", markersize=5, label="mean"),
    ]
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.16), frameon=False, fontsize=8,
                    ncol=4)
    for text in leg.get_texts():
        text.set_color(TEXT)
    _title(ax, "Daily PnL distribution", "XGBoost has the best bad days (highest 5th percentile) and the worst good days (lowest 95th).")
    fig.subplots_adjust(left=0.24, right=0.97, top=0.84, bottom=0.22)
    fig.savefig(OUT_DIR / "daily_pnl_distribution.png", dpi=160)
    plt.close(fig)


def difference_by_day_value(folds: pl.DataFrame) -> None:
    wide = folds.pivot(on="model_key", index=["delivery_day", "oracle_pnl_eur"], values="pnl_eur")
    edges = np.quantile(wide["oracle_pnl_eur"].to_numpy(), [0.2, 0.4, 0.6, 0.8])
    bucket = np.searchsorted(edges, wide["oracle_pnl_eur"].to_numpy(), side="right")
    diff = (wide["xgboost"] - wide["naive_similar_day"]).to_numpy()
    zeros = np.zeros_like(diff)
    stats = [paired_bootstrap_diff(diff[bucket == b], zeros[bucket == b]) for b in range(5)]
    oracle_mean = [wide["oracle_pnl_eur"].to_numpy()[bucket == b].mean() for b in range(5)]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    _style(ax)
    x = np.arange(5)
    means = np.array([m for m, _, _ in stats])
    ax.bar(x, means, width=0.55, color=SERIES["xgboost"], zorder=2)
    ax.vlines(x, [lo for _, lo, _ in stats], [hi for _, _, hi in stats], color=TEXT, linewidth=1.2, zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    for i, m in enumerate(means):
        ax.text(i + 0.3, m, f"{m:+.1f}", va="center", fontsize=8.5, color=TEXT)
    names = ["Quietest fifth", "Second", "Middle", "Fourth", "Most valuable fifth"]
    ax.set_xticks(x, [f"{n}\noracle {o:.0f} EUR/day" for n, o in zip(names, oracle_mean, strict=True)],
                  color=TEXT, fontsize=8.5)
    ax.set_ylabel("XGBoost minus similar-day naive (EUR/day)", color=TEXT_2, fontsize=9)
    _title(ax, "XGBoost loses on the most valuable days",
           "Days grouped by oracle PnL. Bars are mean paired differences with 95% bootstrap intervals.")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.17)
    fig.savefig(OUT_DIR / "difference_by_day_value.png", dpi=160)
    plt.close(fig)


def relative_cumulative_pnl(folds: pl.DataFrame) -> None:
    wide = folds.pivot(on="model_key", index="delivery_day", values="pnl_eur").sort("delivery_day")
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    _style(ax)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    keys = [k for k in wide.columns if k not in ("delivery_day", "naive_similar_day")]
    ends = []
    for key in sorted(keys, key=lambda k: k in SERIES):
        rel = (wide[key] - wide["naive_similar_day"]).cum_sum().to_numpy() / 1000
        color = SERIES.get(key, MUTED)
        ax.plot(wide["delivery_day"], rel, color=color, linewidth=2.0 if key in SERIES else 1.2,
                label=LABELS[key] if key in SERIES else None)
        ends.append((float(rel[-1]), key))
    ends.sort(reverse=True)
    placed: list[float] = []
    edge = blended_transform_factory(ax.transAxes, ax.transData)
    for value, key in ends:
        y = min(value, placed[-1] - 0.32) if placed else value
        placed.append(y)
        ax.text(1.01, y, LABELS[key], transform=edge, va="center", fontsize=8.5,
                color=TEXT if key in SERIES else TEXT_2)
    ax.set_ylabel("Cumulative PnL minus similar-day naive (kEUR)", color=TEXT_2, fontsize=9)
    ax.set_xlim(wide["delivery_day"].min(), wide["delivery_day"].max())
    _month_axis(ax)
    leg = ax.legend(loc="lower left", frameon=False, fontsize=9)
    for text in leg.get_texts():
        text.set_color(TEXT)
    _title(ax, "Running PnL against the naive baseline",
           "Above zero means ahead of the similar-day naive forecast. Falls from a peak are drawdowns.")
    fig.subplots_adjust(left=0.08, right=0.78, top=0.85, bottom=0.1)
    fig.savefig(OUT_DIR / "relative_cumulative_pnl.png", dpi=160)
    plt.close(fig)


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/benchmark/canonical_2024-10_2025-09")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    folds = pl.read_csv(run_dir / "folds.csv", try_parse_dates=True).filter(pl.col("status") == "ok")
    summary = pl.read_csv(run_dir / "summary.csv")
    cumulative_shortfall(folds)
    monthly_capture(folds)
    paired_differences(summary)
    daily_distribution(summary)
    difference_by_day_value(folds)
    relative_cumulative_pnl(folds)
    print(f"Saved figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
