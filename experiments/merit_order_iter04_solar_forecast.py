"""
Iter 4 — Ridge forecaster scaffolding + solar utilisation-rate forecast.

Loads DE_LU market data (post-2019), computes gen_solar / cap_solar utilisation
rate, and evaluates RidgeForecaster on a 38h horizon using 10-fold walk-forward
validation (same canonical protocol as for price forecasting).

After prediction, results are reported in terms of:
  - WAPE per fold and mean WAPE (primary metric for this iteration)
  - Bias per fold and mean bias
  - RMSE per fold

Outputs (written to experiments/results/merit_order_iter04_solar_forecast/{ts}/):
  results_per_fold.csv     — per-fold metrics
  summary.txt              — human-readable summary
  plot_wape_per_fold.png   — WAPE over time
  plot_forecast_sample.png — sample forecast vs actual for one fold
"""

from __future__ import annotations

import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from energy_trading.forecast.models.linear.ridge_forecaster import RidgeForecaster
from energy_trading.evaluation.forecast_validator import ForecastValidator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PARQUET_PATH = Path(__file__).parent.parent / "data/market/DE_LU_market_data_20150101_20251001.parquet"
POST_2019_CUTOFF = "2019-01-01"
QUANTITY_NAME = "utilisation_solar"
HORIZON = 38
FORECAST_HOUR = 10
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 19  # same as canonical protocol (~monthly spacing)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = Path(__file__).parent / f"results/merit_order_iter04_solar_forecast/{TIMESTAMP}"


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------

def load_and_prepare_data(parquet_path: Path) -> pl.DataFrame:
    """Load market data, filter post-2019, compute solar utilisation rate."""
    df = pl.read_parquet(parquet_path)

    # Filter to post-2019 (pre-2019 capacity data unreliable; see iter 1)
    cutoff_dt = datetime(2019, 1, 1, tzinfo=timezone.utc)
    df = df.filter(pl.col("timestamp") >= cutoff_dt)

    # Compute solar utilisation rate (clip to [0, 1])
    df = df.with_columns(
        (pl.col("gen_solar") / pl.col("cap_solar")).clip(0.0, 1.0).alias(QUANTITY_NAME)
    )

    # Rename timestamp -> ds (ForecastValidator standard)
    df = df.rename({"timestamp": "ds"})

    # Sort by time
    df = df.sort("ds")

    # Keep only the columns needed for validation + a few extras for diagnostics
    return df.select(["ds", QUANTITY_NAME, "cap_solar", "gen_solar"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutputs -> {OUT_DIR}\n")

    # -- Load data -----------------------------------------------------------
    print("Loading and preparing data...")
    df = load_and_prepare_data(PARQUET_PATH)
    print(f"  Rows: {len(df):,}  |  Date range: {df['ds'][0]}  ..  {df['ds'][-1]}")
    print(f"  Utilisation rate: min={df[QUANTITY_NAME].min():.4f}  "
          f"max={df[QUANTITY_NAME].max():.4f}  mean={df[QUANTITY_NAME].mean():.4f}")

    # -- Build forecaster ----------------------------------------------------
    forecaster = RidgeForecaster(
        quantity_name=QUANTITY_NAME,
        max_horizon=HORIZON,
        freq="1h",
    )
    print(f"\nForecaster: {forecaster.model_name}")
    print(f"  max_horizon={HORIZON}  |  alphas={forecaster.alphas}")

    # -- Walk-forward validation  -------------------------------------------
    validator = ForecastValidator(
        forecast_hour=FORECAST_HOUR,
        forecast_horizon=HORIZON,
        n_test_periods=N_FOLDS,
        test_frequency_days=TEST_FREQUENCY_DAYS,
        min_training_size=168 * 4,  # 4 weeks minimum
    )

    validation_df = df.select(["ds", QUANTITY_NAME])
    results = validator.validate(forecaster, validation_df, quantity_name=QUANTITY_NAME)
    validator.print_summary(results)

    # -- Per-fold results ----------------------------------------------------
    fold_rows = []
    for m in results.metrics:
        fold_rows.append({
            "fold": results.metrics.index(m) + 1,
            "test_timestamp": str(m.test_timestamp),
            "wape": round(m.wape, 4),
            "bias": round(m.bias, 6),
            "mae": round(m.mae, 6),
            "rmse": round(m.rmse, 6),
        })

    folds_df = pl.DataFrame(fold_rows)
    folds_df.write_csv(OUT_DIR / "results_per_fold.csv")
    print("\nPer-fold results:")
    print(folds_df.to_pandas().to_string(index=False))

    # -- Summary statistics ---------------------------------------------------
    stats = results.summary_stats()
    mean_wape = stats["mean_wape"]
    std_wape = stats["std_wape"]
    mean_bias = stats["mean_bias"]
    mean_rmse = stats["mean_rmse"]

    wapes = [m.wape for m in results.metrics]
    test_dates = [m.test_timestamp for m in results.metrics]
    month_labels = [ts.strftime("%Y-%m") for ts in test_dates]

    # Month-by-month patterns
    wape_by_month = list(zip(month_labels, [round(w, 2) for w in wapes]))

    summary_text = textwrap.dedent(f"""
    Iter 4 — Solar Utilisation-Rate Forecast (RidgeForecaster)
    ===========================================================
    Data: DE_LU post-2019, {len(df):,} rows
    Target: gen_solar / cap_solar (utilisation rate, clipped [0,1])
    Forecaster: {forecaster.model_name}
    Horizon: {HORIZON}h  |  Folds: {len(results.metrics)}  |  Forecast hour: {FORECAST_HOUR}:00 UTC
    Test frequency: every {TEST_FREQUENCY_DAYS} days

    RESULTS
    -------
    Mean WAPE : {mean_wape:.2f}% +/- {std_wape:.2f}%
    Mean Bias : {mean_bias:+.6f}
    Mean RMSE : {mean_rmse:.6f}

    Per-fold WAPE (month: WAPE%):
    {chr(10).join(f"  {m}: {w}%" for m, w in wape_by_month)}

    INTERPRETATION
    --------------
    - Solar utilisation rate forecasting with pure temporal features
      (no NWP, no cloud cover) is expected to yield WAPE ~30-50%.
    - The cyclic features (sin/cos hour, sin/cos doy) capture the
      deterministic envelope of solar production.
    - Lag-24h and lag-168h capture persistence and weekly regime.
    - Residuals are dominated by cloud-cover variability — the irreducible
      error without weather inputs.
    - Folds with high WAPE likely correspond to high solar season (summer)
      where absolute MW are larger but weather volatility is higher.
    - Negative bias = model under-forecasts mean utilisation.
    - Positive bias = model over-forecasts (predicting too much production).
    """).strip()

    print("\n" + summary_text)
    (OUT_DIR / "summary.txt").write_text(summary_text)

    # -- Plots ---------------------------------------------------------------

    # 1. WAPE per fold
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Solar Utilisation-Rate Forecast — Ridge (iter 4)", fontsize=13)

    ax = axes[0]
    ax.bar(range(1, len(wapes) + 1), wapes, color="steelblue", edgecolor="black")
    ax.axhline(mean_wape, color="red", linestyle="--", label=f"mean={mean_wape:.1f}%")
    ax.set_xlabel("Fold")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("WAPE per fold")
    ax.set_xticks(range(1, len(wapes) + 1))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Scatter forecast vs actual (all folds combined)
    ax2 = axes[1]
    actual_all = results.actuals[QUANTITY_NAME].to_numpy()
    forecast_all = results.forecasts[QUANTITY_NAME].to_numpy()
    ax2.scatter(actual_all, forecast_all, alpha=0.2, s=5, color="steelblue")
    mn = min(actual_all.min(), forecast_all.min())
    mx = max(actual_all.max(), forecast_all.max())
    ax2.plot([mn, mx], [mn, mx], "r--", label="perfect forecast")
    ax2.set_xlabel("Actual utilisation rate")
    ax2.set_ylabel("Forecast utilisation rate")
    ax2.set_title("Forecast vs Actual (all folds)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "plot_wape_per_fold.png", dpi=120, bbox_inches="tight")
    plt.close()

    # 3. Sample forecast vs actual for last fold
    if len(results.metrics) > 0:
        last_fold = len(results.metrics)
        fold_forecasts = results.forecasts.filter(pl.col("fold") == last_fold)
        fold_actuals = results.actuals.filter(pl.col("fold") == last_fold)

        fig2, ax3 = plt.subplots(figsize=(14, 5))
        hours = list(range(1, len(fold_actuals) + 1))
        ax3.plot(hours, fold_actuals[QUANTITY_NAME].to_numpy(), label="Actual", color="black")
        ax3.plot(hours, fold_forecasts[QUANTITY_NAME].to_numpy(), label="Forecast (Ridge)", color="steelblue", linestyle="--")
        ax3.set_xlabel("Horizon (hours)")
        ax3.set_ylabel("Solar utilisation rate")
        ax3.set_title(f"Sample forecast vs actual — Fold {last_fold} ({results.test_timestamps[-1].strftime('%Y-%m-%d')})")
        ax3.legend()
        ax3.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "plot_forecast_sample.png", dpi=120, bbox_inches="tight")
        plt.close()

    print(f"\nDone. Results saved to: {OUT_DIR}")
    print(f"\nKEY RESULT: mean WAPE = {mean_wape:.2f}% +/- {std_wape:.2f}%")


if __name__ == "__main__":
    main()
