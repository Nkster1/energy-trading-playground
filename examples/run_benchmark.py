"""Canonical day-ahead benchmark.

One fold per delivery day, MILP dispatch on the forecast, PnL at actual prices.
See ``energy_trading.evaluation.day_ahead_backtest`` for the protocol.

    .venv/bin/python examples/run_benchmark.py                      # Oct 2024 - Sep 2025, all models
    .venv/bin/python examples/run_benchmark.py --last-day 2024-10-07 --models naive_daily,xgboost
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import warnings
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import polars as pl
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))

from walk_forward_common import load_market_data, make_mstl

from energy_trading.evaluation.day_ahead_backtest import (
    DayAheadBacktestConfig,
    bootstrap_capture,
    daily_pnl_distribution,
    delivery_windows,
    paired_bootstrap_diff,
    run_fold,
)
from energy_trading.forecast.models.base import IForecaster
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostWithResidualLoad,
)
from energy_trading.forecast.models.statistical.seasonal_naive import SeasonalNaive, SimilarDayNaive

DATA_PATH = Path("data/market/DE_LU_market_data_20150101_20251001.parquet")
OUTPUT_ROOT = Path("data/benchmark")
BASELINE = "naive_similar_day"

_XGB_LAGS = [*range(1, 25), 48, 72, 96, 120, 144, 168, 192]
_XGB_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 3,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "min_child_weight": 5,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": 1,
}


def _xgb(horizon: int, name: str, extra: dict | None = None, tail_weight_alpha: float = 0.0) -> MLForecastXGBoost:
    return MLForecastXGBoost(
        quantity_name="price",
        max_horizon=horizon,
        freq="1h",
        lags=_XGB_LAGS,
        rolling_windows=[24, 168],
        xgb_params={**_XGB_PARAMS, **(extra or {})},
        tail_weight_alpha=tail_weight_alpha,
        model_name_override=name,
    )


def model_registry(horizon: int) -> dict[str, Callable[[], IForecaster]]:
    return {
        "naive_similar_day": lambda: SimilarDayNaive(quantity_name="price"),
        "naive_daily": lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        "naive_weekly": lambda: SeasonalNaive(quantity_name="price", seasonal_period=168, freq="1h"),
        "mstl": make_mstl,
        "xgboost": lambda: _xgb(horizon, "XGBoost"),
        "xgboost_combined": lambda: _xgb(
            horizon,
            "XGBoost q0.8 + tail weights",
            extra={"objective": "reg:quantileerror", "quantile_alpha": 0.80},
            tail_weight_alpha=3.0,
        ),
        # Residual-load lag 168 h only: shorter lags would use demand and generation
        # actuals that are not published at bid time.
        "xgboost_residload": lambda: MLForecastXGBoostWithResidualLoad(
            quantity_name="price",
            max_horizon=horizon,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            resid_lags=[168],
            xgb_params=dict(_XGB_PARAMS),
            model_name_override="XGBoost + residual load",
        ),
    }


def _run_one(model_key: str, data: pl.DataFrame, window, config: DayAheadBacktestConfig):
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    factory = model_registry(config.horizon)[model_key]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            row, hourly = run_fold(factory, data, window, config)
        row["model_key"] = model_key
        row["status"] = "ok"
        return row, hourly.with_columns(pl.lit(model_key).alias("model_key"))
    except Exception as exc:  # report the failure, keep the run going
        return {"model_key": model_key, "delivery_day": window.delivery_day, "status": f"error: {exc}"}, None


def summarise(folds: pl.DataFrame, config: DayAheadBacktestConfig) -> tuple[pl.DataFrame, dict]:
    ok = folds.filter(pl.col("status") == "ok")
    days = ok.group_by("delivery_day").agg(pl.len().alias("n")).filter(pl.col("n") == ok["model_key"].n_unique())
    ok = ok.filter(pl.col("delivery_day").is_in(days["delivery_day"].implode()))

    base = ok.filter(pl.col("model_key") == BASELINE).sort("delivery_day")
    rows = []
    for key in ok["model_key"].unique(maintain_order=True):
        m = ok.filter(pl.col("model_key") == key).sort("delivery_day")
        capture, lo, hi = bootstrap_capture(m["pnl_eur"].to_numpy(), m["oracle_pnl_eur"].to_numpy())
        row = {
            "model_key": key,
            "model_name": m["model_name"][0],
            "days": m.height,
            "pnl_eur": m["pnl_eur"].sum(),
            "capture": capture,
            "capture_lo": lo,
            "capture_hi": hi,
            "greedy_capture": m["greedy_pnl_eur"].sum() / m["oracle_pnl_eur"].sum(),
            "mean_spearman": m["spearman"].mean(),
            "wape": m["wape"].mean(),
            "rmse": m["rmse"].mean(),
            "fit_s": m["fit_s"].mean(),
        }
        row.update(
            daily_pnl_distribution(
                m["pnl_eur"].to_numpy(),
                m["oracle_pnl_eur"].to_numpy(),
                baseline=base["pnl_eur"].to_numpy() if base.height and key != BASELINE else None,
            )
        )
        if base.height and key != BASELINE:
            d, dlo, dhi = paired_bootstrap_diff(m["pnl_eur"].to_numpy(), base["pnl_eur"].to_numpy())
            row.update({"vs_baseline_eur_per_day": d, "vs_baseline_lo": dlo, "vs_baseline_hi": dhi})
        rows.append(row)
    summary = pl.DataFrame(rows).sort("capture", descending=True)
    meta = {
        "first_delivery_day": str(config.first_delivery_day),
        "last_delivery_day": str(config.last_delivery_day),
        "days_scored": days.height,
        "oracle_pnl_eur": float(base["oracle_pnl_eur"].sum()) if base.height else None,
        "battery": f"{config.battery_capacity_mwh} MWh / {config.battery_power_mw} MW, "
        f"{config.round_trip_efficiency:.0%} round trip",
        "train_days": config.train_days,
        "baseline": BASELINE,
        "failures": folds.filter(pl.col("status") != "ok").select("model_key", "delivery_day", "status").to_dicts(),
    }
    return summary, meta


def write_markdown(summary: pl.DataFrame, meta: dict, path: Path) -> None:
    lines = [
        "# Day-ahead benchmark",
        "",
        f"Delivery days {meta['first_delivery_day']} to {meta['last_delivery_day']} "
        f"({meta['days_scored']} days scored), DE-LU day-ahead prices, {meta['battery']}, "
        f"{meta['train_days']}-day rolling training window. Oracle PnL {meta['oracle_pnl_eur']:,.0f} EUR.",
        "",
        "Capture is realised MILP PnL divided by oracle PnL, with a 95% bootstrap interval over days. "
        f"The last column is the mean daily PnL difference against `{meta['baseline']}`, paired by day.",
        "",
        "| Model | Capture | 95% CI | PnL (EUR) | Greedy capture | Spearman | WAPE | RMSE | vs naive (EUR/day) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.iter_rows(named=True):
        vs = ""
        if r.get("vs_baseline_eur_per_day") is not None:
            vs = f"{r['vs_baseline_eur_per_day']:+.1f} [{r['vs_baseline_lo']:+.1f}, {r['vs_baseline_hi']:+.1f}]"
        lines.append(
            f"| {r['model_name']} | {r['capture']:.1%} | {r['capture_lo']:.1%} to {r['capture_hi']:.1%} "
            f"| {r['pnl_eur']:,.0f} | {r['greedy_capture']:.1%} | {r['mean_spearman']:.2f} "
            f"| {r['wape']:.1f}% | {r['rmse']:.1f} | {vs} |"
        )
    lines += [
        "",
        "Distribution of daily PnL (EUR/day). Tail mean is the mean of the worst 5% of days. Max drawdown is the",
        "largest fall of cumulative PnL from its peak; vs naive it is the largest fall of the cumulative",
        "difference to the baseline. Win rate is the share of days with strictly higher PnL than the baseline.",
        "",
        "| Model | Mean | p5 | p25 | p50 | p75 | p95 | Worst day | Loss days | Tail mean | Max drawdown "
        "| Win rate vs naive | Max drawdown vs naive |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.iter_rows(named=True):
        win = f"{r['win_rate']:.0%}" if r.get("win_rate") is not None else ""
        dd_vs = f"{r['max_drawdown_vs_baseline']:,.0f}" if r.get("max_drawdown_vs_baseline") is not None else ""
        lines.append(
            f"| {r['model_name']} | {r['mean']:.1f} | {r['p5']:.1f} | {r['p25']:.1f} | {r['p50']:.1f} "
            f"| {r['p75']:.1f} | {r['p95']:.1f} | {r['worst_day']:.1f} | {r['loss_days']:.0f} "
            f"| {r['tail_mean']:.1f} | {r['max_drawdown']:.1f} | {win} | {dd_vs} |"
        )
    if meta["failures"]:
        lines += ["", f"{len(meta['failures'])} folds failed and were excluded; see summary.json."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-day", default="2024-10-01")
    parser.add_argument("--last-day", default="2025-09-30")
    parser.add_argument("--models", default=",".join(model_registry(25)))
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--resummarise", type=Path, default=None, help="Recompute summary files from an existing run's folds.csv"
    )
    args = parser.parse_args()

    config = DayAheadBacktestConfig(
        first_delivery_day=date.fromisoformat(args.first_day),
        last_delivery_day=date.fromisoformat(args.last_day),
    )
    if args.resummarise:
        folds = pl.read_csv(args.resummarise / "folds.csv", try_parse_dates=True)
        _write_summary(folds, config, args.resummarise)
        return

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(model_keys) - set(model_registry(config.horizon))
    if unknown:
        raise SystemExit(f"Unknown models: {sorted(unknown)}")

    data = load_market_data(DATA_PATH).with_columns(pl.col("ds").cast(pl.Datetime("us")))
    windows = delivery_windows(config)
    out_dir = args.output or OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(windows)} delivery days x {len(model_keys)} models on {args.n_jobs} workers -> {out_dir}")

    tasks = [(key, w) for key in model_keys for w in windows]
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_run_one)(key, data, w, config) for key, w in tasks
    )

    folds = pl.DataFrame([r for r, _ in results], infer_schema_length=None)
    hourly = [h for _, h in results if h is not None]
    folds.write_csv(out_dir / "folds.csv")
    if hourly:
        pl.concat(hourly, how="diagonal").write_parquet(out_dir / "hourly.parquet")

    _write_summary(folds, config, out_dir)


def _write_summary(folds: pl.DataFrame, config: DayAheadBacktestConfig, out_dir: Path) -> None:
    summary, meta = summarise(folds, config)
    summary.write_csv(out_dir / "summary.csv")
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "models": summary.to_dicts()}, indent=2, default=str))
    write_markdown(summary, meta, out_dir / "summary.md")
    print((out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
