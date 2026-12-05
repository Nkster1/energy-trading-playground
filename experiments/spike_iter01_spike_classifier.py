"""
Spike Prediction CVaR — Iter 01: Spike Classifier LR vs XGBoost

Evaluates SpikePriceClassifier (logistic regression and XGBoost) on 10-fold
walk-forward cross-validation for predicting P(price_t > rolling_p90_theta).

Features (all 24h-lagged):
  - residual_demand_da = load - solar - wind_onshore - wind_offshore (lag-24)
  - wind_speed_100m_da from DE_LU NWP parquet (lag-24)
  - cloudcover_da from DE_LU NWP parquet (lag-24)
  - sin_hour, cos_hour of the target hour
  - sin_doy, cos_doy of the target date
  - dow_sin, dow_cos of the target date
  - residual_demand_rolling7d_da = 7d rolling mean of residual_demand, lag-24

Cross-validation: 10-fold walk-forward, same protocol as NWP iters.

Outputs (experiments/results/spike_iter01_spike_classifier/YYYYMMDD_HHMMSS/):
  plots/
    roc_curves_lr_vs_xgb.png
    precision_recall_curves.png
    calibration_reliability_diagram.png
    feature_importance_lr.png
    feature_importance_xgb.png
    spike_probability_time_series.png
    hourly_spike_probability_profile.png
    fold_level_metrics.png
  summary.md
  fold_metrics.csv
"""

from __future__ import annotations

import csv
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from energy_trading.merit_order.spike_price_classifier import SpikePriceClassifier

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
MARKET_DATA = REPO_ROOT / "data/market/DE_LU_market_data_20150101_20251001.parquet"
NWP_DE_LU = REPO_ROOT / "data" / "nwp" / "open_meteo_DE_LU_2019_2025.parquet"

HORIZON = 38
N_FOLDS = 10
TEST_FREQUENCY_DAYS = 38  # 2x horizon gap — no test period overlaps
ROLLING_WINDOW_HOURS = 90 * 24  # 90-day rolling p90
THRESHOLD_QUANTILE = 0.90
LOCKED_BASELINE_CAPTURE = 85.76
HARD_STOP_AUROC = 0.65

TIMESTAMP = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = REPO_ROOT / "experiments" / "results" / "spike_iter01_spike_classifier" / TIMESTAMP
PLOTS_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
print(f"Results dir: {OUT_DIR}")

SAVED_PLOTS: list[str] = []

FEATURE_COLS = [
    "residual_demand_da",
    "wind_speed_100m_da",
    "cloudcover_da",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "dow_sin",
    "dow_cos",
    "residual_demand_rolling7d_da",
]


def save_fig(fig: plt.Figure, name: str) -> None:
    p = PLOTS_DIR / name
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    SAVED_PLOTS.append(str(p.relative_to(OUT_DIR)))
    print(f"  Saved: {p}")


# ---------------------------------------------------------------------------
# Step 1: Load market data (post-2019)
# ---------------------------------------------------------------------------
print("\n=== Step 1: Load market data (post-2019) ===")
df_market_raw = pl.read_parquet(MARKET_DATA)
cutoff = pl.lit("2019-01-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC")
df_market_raw = df_market_raw.filter(pl.col("timestamp") >= cutoff)
df_market_raw = df_market_raw.with_columns(
    pl.col("timestamp").dt.cast_time_unit("us").alias("ds")
)
df_market_raw = df_market_raw.sort("ds")
print(f"Market data: {df_market_raw.shape[0]:,} rows, {df_market_raw['ds'].min()} to {df_market_raw['ds'].max()}")

# ---------------------------------------------------------------------------
# Step 2: Load NWP parquet
# ---------------------------------------------------------------------------
print("\n=== Step 2: Load DE_LU NWP parquet ===")
df_nwp_de = pl.read_parquet(NWP_DE_LU)
print(f"DE_LU NWP: {df_nwp_de.shape[0]:,} rows, cols: {df_nwp_de.columns}")

# ---------------------------------------------------------------------------
# Step 3: Join NWP to market data
# ---------------------------------------------------------------------------
print("\n=== Step 3: Join NWP to market data ===")
df_joined = df_market_raw.join(
    df_nwp_de.rename({"time": "ds"}),
    on="ds",
    how="left",
)
print(f"Joined: {df_joined.shape[0]:,} rows")
for col in ["cloudcover", "wind_speed_100m"]:
    nan_frac = df_joined[col].is_null().mean()
    print(f"  {col} NaN fraction: {nan_frac:.3%}")

# ---------------------------------------------------------------------------
# Step 4: Compute features
# ---------------------------------------------------------------------------
print("\n=== Step 4: Compute features ===")

# Residual demand = load - solar - wind_onshore - wind_offshore
df_feat = df_joined.with_columns(
    (
        pl.col("demand").fill_null(0)
        - pl.col("gen_solar").fill_null(0)
        - pl.col("gen_wind_onshore").fill_null(0)
        - pl.col("gen_wind_offshore").fill_null(0)
    ).alias("residual_demand")
)

# Lag residual_demand by 24h → residual_demand_da
df_feat = df_feat.with_columns(
    pl.col("residual_demand").shift(24).alias("residual_demand_da"),
    # 7d rolling mean of residual_demand, lag-24
    pl.col("residual_demand").rolling_mean(window_size=168).shift(24).alias("residual_demand_rolling7d_da"),
    # NWP features: 24h-lagged (same as _da convention in nwp_feature_builders)
    pl.col("wind_speed_100m").shift(24).alias("wind_speed_100m_da"),
    pl.col("cloudcover").shift(24).alias("cloudcover_da"),
)

# Temporal cyclic features — computed from target timestamp (forecast hour is known)
df_feat = df_feat.with_columns(
    pl.col("ds").dt.hour().cast(pl.Float64).alias("_hour"),
    pl.col("ds").dt.ordinal_day().cast(pl.Float64).alias("_doy"),
    pl.col("ds").dt.weekday().cast(pl.Float64).alias("_dow"),
)

df_feat = df_feat.with_columns(
    (2 * np.pi * pl.col("_hour") / 24).sin().alias("sin_hour"),
    (2 * np.pi * pl.col("_hour") / 24).cos().alias("cos_hour"),
    (2 * np.pi * pl.col("_doy") / 365.25).sin().alias("sin_doy"),
    (2 * np.pi * pl.col("_doy") / 365.25).cos().alias("cos_doy"),
    (2 * np.pi * pl.col("_dow") / 7).sin().alias("dow_sin"),
    (2 * np.pi * pl.col("_dow") / 7).cos().alias("dow_cos"),
).drop(["_hour", "_doy", "_dow"])

print(f"Feature DataFrame: {df_feat.shape}")
# Check NaN in features
for col in FEATURE_COLS:
    nan_frac = df_feat[col].is_null().mean() if col in df_feat.columns else float("nan")
    print(f"  {col} NaN fraction: {nan_frac:.3%}")

# ---------------------------------------------------------------------------
# Step 5: Walk-forward 10-fold cross-validation
# ---------------------------------------------------------------------------
print("\n=== Step 5: Walk-forward 10-fold cross-validation ===")

# Compute test timestamps using same spacing as NWP iters
# Start from 2 years into the data so rolling window is warm
ts_series = df_feat["ds"].sort()
total_hours = len(ts_series)

# Find test timestamps: take evenly spaced test fold start times
# using the same strategy as ForecastValidator (last N test periods, spaced by TEST_FREQUENCY_DAYS)
test_spacing_hours = TEST_FREQUENCY_DAYS * 24
# Select last N_FOLDS test starts from the timeline, spaced by test_spacing_hours
test_start_idx = total_hours - N_FOLDS * test_spacing_hours
if test_start_idx < ROLLING_WINDOW_HOURS + 168 * 10:
    test_start_idx = ROLLING_WINDOW_HOURS + 168 * 10

test_timestamps = []
for i in range(N_FOLDS):
    idx = test_start_idx + i * test_spacing_hours
    if idx + HORIZON < total_hours:
        test_timestamps.append(ts_series[idx])

print(f"  Test timestamps ({len(test_timestamps)} folds): {test_timestamps[0]} ... {test_timestamps[-1]}")

# Store fold results
fold_results: list[dict] = []

# Storage for aggregate plot data
fold_roc_data_lr = []  # list of (fpr, tpr, auroc)
fold_roc_data_xgb = []
fold_pr_data_lr = []  # list of (recall, precision, ap)
fold_pr_data_xgb = []
fold_proba_lr = []  # test probabilities for calibration
fold_proba_xgb = []
fold_labels = []   # true spike labels per fold

# Best fold for time-series plot (highest XGB AUROC)
best_fold_idx = None
best_fold_auroc_xgb = -1.0
best_fold_data: dict = {}

for fold_i, test_ts in enumerate(test_timestamps, 1):
    print(f"\n--- Fold {fold_i}/{len(test_timestamps)}: test_ts={test_ts} ---")

    # Train: everything before test_ts
    # Test: test_ts to test_ts + HORIZON hours
    import datetime as _dt
    test_end = test_ts + _dt.timedelta(hours=HORIZON)

    df_train = df_feat.filter(pl.col("ds") < test_ts).sort("ds")
    df_test = df_feat.filter(
        (pl.col("ds") >= test_ts) & (pl.col("ds") < test_end)
    ).sort("ds").head(HORIZON)

    if len(df_train) < ROLLING_WINDOW_HOURS + 500:
        print(f"  Skipping fold {fold_i}: insufficient training data ({len(df_train)} rows)")
        continue
    if len(df_test) < HORIZON // 2:
        print(f"  Skipping fold {fold_i}: insufficient test data ({len(df_test)} rows)")
        continue

    # --- Compute theta on training data (no future leakage) ---
    theta_train = SpikePriceClassifier.compute_rolling_threshold(
        df_train["price"],
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
        shift_hours=24,
    ).to_numpy()
    # Fold threshold = last valid training theta
    valid_theta = theta_train[np.isfinite(theta_train)]
    fold_threshold = float(valid_theta[-1]) if len(valid_theta) > 0 else float("nan")
    print(f"  Train size: {len(df_train)}, Fold threshold: {fold_threshold:.2f} EUR/MWh")

    # Label test data using fold_threshold (single value from end of training window)
    test_prices = df_test["price"].to_numpy().astype(float)
    y_test = (test_prices > fold_threshold).astype(int)
    n_pos = y_test.sum()
    print(f"  Test spikes: {n_pos}/{len(y_test)} ({n_pos/len(y_test)*100:.1f}%)")

    if n_pos == 0:
        print(f"  No spikes in test window — skipping classification metrics for fold {fold_i}")
        # Still train classifiers but record NaN metrics
        fold_results.append({
            "fold": fold_i,
            "n_train": len(df_train),
            "n_test": len(y_test),
            "n_spikes": n_pos,
            "fold_threshold": fold_threshold,
            "auroc_lr": float("nan"),
            "auroc_xgb": float("nan"),
            "ap_lr": float("nan"),
            "ap_xgb": float("nan"),
            "brier_lr": float("nan"),
            "brier_xgb": float("nan"),
            "prec_top10_lr": float("nan"),
            "prec_top10_xgb": float("nan"),
        })
        continue

    # --- Fit Logistic Regression ---
    clf_lr = SpikePriceClassifier(
        model_type="logistic",
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf_lr.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba_lr = clf_lr.predict_proba(df_test, feature_cols=FEATURE_COLS)

    # --- Fit XGBoost ---
    clf_xgb = SpikePriceClassifier(
        model_type="xgboost",
        rolling_window_hours=ROLLING_WINDOW_HOURS,
        threshold_quantile=THRESHOLD_QUANTILE,
    )
    clf_xgb.fit(df_train, price_col="price", feature_cols=FEATURE_COLS)
    proba_xgb = clf_xgb.predict_proba(df_test, feature_cols=FEATURE_COLS)

    # Filter valid predictions (non-NaN)
    valid_mask = np.isfinite(proba_lr) & np.isfinite(proba_xgb)
    y_test_v = y_test[valid_mask]
    proba_lr_v = proba_lr[valid_mask]
    proba_xgb_v = proba_xgb[valid_mask]

    if len(y_test_v) < 2 or y_test_v.sum() == 0:
        print(f"  Insufficient valid predictions for fold {fold_i}")
        fold_results.append({
            "fold": fold_i, "n_train": len(df_train), "n_test": len(y_test),
            "n_spikes": n_pos, "fold_threshold": fold_threshold,
            "auroc_lr": float("nan"), "auroc_xgb": float("nan"),
            "ap_lr": float("nan"), "ap_xgb": float("nan"),
            "brier_lr": float("nan"), "brier_xgb": float("nan"),
            "prec_top10_lr": float("nan"), "prec_top10_xgb": float("nan"),
        })
        continue

    # --- Compute metrics ---
    try:
        auroc_lr = roc_auc_score(y_test_v, proba_lr_v)
        auroc_xgb = roc_auc_score(y_test_v, proba_xgb_v)
    except Exception:
        auroc_lr = auroc_xgb = float("nan")

    ap_lr = average_precision_score(y_test_v, proba_lr_v)
    ap_xgb = average_precision_score(y_test_v, proba_xgb_v)
    brier_lr = brier_score_loss(y_test_v, proba_lr_v)
    brier_xgb = brier_score_loss(y_test_v, proba_xgb_v)

    # Precision@top-10%: of top decile by predicted probability, fraction that are actual spikes
    k10 = max(1, len(y_test_v) // 10)
    top10_idx_lr = np.argsort(proba_lr_v)[-k10:]
    top10_idx_xgb = np.argsort(proba_xgb_v)[-k10:]
    prec_top10_lr = float(y_test_v[top10_idx_lr].mean())
    prec_top10_xgb = float(y_test_v[top10_idx_xgb].mean())

    print(f"  LR:  AUROC={auroc_lr:.4f}  AP={ap_lr:.4f}  Brier={brier_lr:.4f}  P@10%={prec_top10_lr:.4f}")
    print(f"  XGB: AUROC={auroc_xgb:.4f}  AP={ap_xgb:.4f}  Brier={brier_xgb:.4f}  P@10%={prec_top10_xgb:.4f}")

    # --- Collect ROC / PR data ---
    fpr_lr, tpr_lr, _ = roc_curve(y_test_v, proba_lr_v)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test_v, proba_xgb_v)
    fold_roc_data_lr.append((fpr_lr, tpr_lr, auroc_lr))
    fold_roc_data_xgb.append((fpr_xgb, tpr_xgb, auroc_xgb))

    prec_arr_lr, rec_arr_lr, _ = precision_recall_curve(y_test_v, proba_lr_v)
    prec_arr_xgb, rec_arr_xgb, _ = precision_recall_curve(y_test_v, proba_xgb_v)
    fold_pr_data_lr.append((rec_arr_lr, prec_arr_lr, ap_lr))
    fold_pr_data_xgb.append((rec_arr_xgb, prec_arr_xgb, ap_xgb))

    fold_proba_lr.append(proba_lr_v)
    fold_proba_xgb.append(proba_xgb_v)
    fold_labels.append(y_test_v)

    # Track best fold for time-series plot
    if np.isfinite(auroc_xgb) and auroc_xgb > best_fold_auroc_xgb:
        best_fold_auroc_xgb = auroc_xgb
        best_fold_idx = fold_i
        best_fold_data = {
            "ds": df_test["ds"].to_numpy(),
            "price": test_prices,
            "proba_lr": proba_lr,
            "proba_xgb": proba_xgb,
            "y_test": y_test,
            "fold_threshold": fold_threshold,
        }

    fold_results.append({
        "fold": fold_i,
        "n_train": len(df_train),
        "n_test": len(y_test),
        "n_spikes": n_pos,
        "fold_threshold": fold_threshold,
        "auroc_lr": auroc_lr,
        "auroc_xgb": auroc_xgb,
        "ap_lr": ap_lr,
        "ap_xgb": ap_xgb,
        "brier_lr": brier_lr,
        "brier_xgb": brier_xgb,
        "prec_top10_lr": prec_top10_lr,
        "prec_top10_xgb": prec_top10_xgb,
    })

# Also fit final models on all data for feature importance plots and hourly profile
print("\n=== Fit final models on last fold training data for feature importance ===")
last_test_ts = test_timestamps[-1]
import datetime as _dt_final
last_test_end = last_test_ts + _dt_final.timedelta(hours=HORIZON)
df_train_final = df_feat.filter(pl.col("ds") < last_test_ts).sort("ds")

clf_lr_final = SpikePriceClassifier(
    model_type="logistic",
    rolling_window_hours=ROLLING_WINDOW_HOURS,
    threshold_quantile=THRESHOLD_QUANTILE,
)
clf_xgb_final = SpikePriceClassifier(
    model_type="xgboost",
    rolling_window_hours=ROLLING_WINDOW_HOURS,
    threshold_quantile=THRESHOLD_QUANTILE,
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    clf_lr_final.fit(df_train_final, price_col="price", feature_cols=FEATURE_COLS)
clf_xgb_final.fit(df_train_final, price_col="price", feature_cols=FEATURE_COLS)

# For hourly spike probability profile: predict on all post-2020 test data
df_post2020 = df_feat.filter(pl.col("ds") >= pl.lit("2020-01-01").str.to_datetime("%Y-%m-%d").dt.replace_time_zone("UTC"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    proba_lr_all = clf_lr_final.predict_proba(df_post2020, feature_cols=FEATURE_COLS)
proba_xgb_all = clf_xgb_final.predict_proba(df_post2020, feature_cols=FEATURE_COLS)
hours_all = df_post2020["ds"].dt.hour().to_numpy()

# ---------------------------------------------------------------------------
# Step 6: Save fold metrics CSV
# ---------------------------------------------------------------------------
print("\n=== Step 6: Save fold metrics CSV ===")

with open(OUT_DIR / "fold_metrics.csv", "w", newline="") as f:
    fieldnames = [
        "fold", "n_train", "n_test", "n_spikes", "fold_threshold",
        "auroc_lr", "auroc_xgb", "ap_lr", "ap_xgb",
        "brier_lr", "brier_xgb", "prec_top10_lr", "prec_top10_xgb",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(fold_results)
print(f"  Saved: {OUT_DIR / 'fold_metrics.csv'}")

# Compute aggregate metrics
valid_folds = [r for r in fold_results if np.isfinite(r["auroc_lr"])]
if valid_folds:
    mean_auroc_lr = float(np.mean([r["auroc_lr"] for r in valid_folds]))
    std_auroc_lr = float(np.std([r["auroc_lr"] for r in valid_folds]))
    mean_auroc_xgb = float(np.mean([r["auroc_xgb"] for r in valid_folds]))
    std_auroc_xgb = float(np.std([r["auroc_xgb"] for r in valid_folds]))
    mean_ap_lr = float(np.mean([r["ap_lr"] for r in valid_folds]))
    std_ap_lr = float(np.std([r["ap_lr"] for r in valid_folds]))
    mean_ap_xgb = float(np.mean([r["ap_xgb"] for r in valid_folds]))
    std_ap_xgb = float(np.std([r["ap_xgb"] for r in valid_folds]))
    mean_brier_lr = float(np.mean([r["brier_lr"] for r in valid_folds]))
    mean_brier_xgb = float(np.mean([r["brier_xgb"] for r in valid_folds]))
    mean_p10_lr = float(np.mean([r["prec_top10_lr"] for r in valid_folds]))
    mean_p10_xgb = float(np.mean([r["prec_top10_xgb"] for r in valid_folds]))
else:
    mean_auroc_lr = std_auroc_lr = mean_auroc_xgb = std_auroc_xgb = float("nan")
    mean_ap_lr = std_ap_lr = mean_ap_xgb = std_ap_xgb = float("nan")
    mean_brier_lr = mean_brier_xgb = mean_p10_lr = mean_p10_xgb = float("nan")

print(f"\nAggregate metrics ({len(valid_folds)} valid folds):")
print(f"  LR:  AUROC={mean_auroc_lr:.4f}±{std_auroc_lr:.4f}  AP={mean_ap_lr:.4f}  Brier={mean_brier_lr:.4f}  P@10%={mean_p10_lr:.4f}")
print(f"  XGB: AUROC={mean_auroc_xgb:.4f}±{std_auroc_xgb:.4f}  AP={mean_ap_xgb:.4f}  Brier={mean_brier_xgb:.4f}  P@10%={mean_p10_xgb:.4f}")

# Stop condition check
hard_stop = mean_auroc_xgb < HARD_STOP_AUROC
print(f"\n  Hard stop (XGB AUROC < {HARD_STOP_AUROC}): {hard_stop}")

# ---------------------------------------------------------------------------
# Step 7: Plots
# ---------------------------------------------------------------------------
print("\n=== Step 7: Plots ===")

# ---- Plot 1: ROC curves LR vs XGB ----
if fold_roc_data_lr and fold_roc_data_xgb:
    fig, ax = plt.subplots(figsize=(8, 6))
    common_fpr = np.linspace(0, 1, 200)

    tprs_lr_interp = [np.interp(common_fpr, fpr, tpr) for fpr, tpr, _ in fold_roc_data_lr]
    tprs_xgb_interp = [np.interp(common_fpr, fpr, tpr) for fpr, tpr, _ in fold_roc_data_xgb]

    mean_tpr_lr = np.mean(tprs_lr_interp, axis=0)
    std_tpr_lr = np.std(tprs_lr_interp, axis=0)
    mean_tpr_xgb = np.mean(tprs_xgb_interp, axis=0)
    std_tpr_xgb = np.std(tprs_xgb_interp, axis=0)

    aurocs_lr = [a for _, _, a in fold_roc_data_lr]
    aurocs_xgb = [a for _, _, a in fold_roc_data_xgb]

    ax.plot(common_fpr, mean_tpr_lr, color="steelblue", lw=2,
            label=f"LR mean AUROC={np.mean(aurocs_lr):.3f}±{np.std(aurocs_lr):.3f}")
    ax.fill_between(common_fpr, mean_tpr_lr - std_tpr_lr, mean_tpr_lr + std_tpr_lr,
                    alpha=0.2, color="steelblue")
    ax.plot(common_fpr, mean_tpr_xgb, color="darkorange", lw=2,
            label=f"XGB mean AUROC={np.mean(aurocs_xgb):.3f}±{np.std(aurocs_xgb):.3f}")
    ax.fill_between(common_fpr, mean_tpr_xgb - std_tpr_xgb, mean_tpr_xgb + std_tpr_xgb,
                    alpha=0.2, color="darkorange")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUROC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Mean ROC Curves ± 1 Std: LR vs XGBoost (10-fold walk-forward)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    save_fig(fig, "roc_curves_lr_vs_xgb.png")

# ---- Plot 2: Precision-Recall curves ----
if fold_pr_data_lr and fold_pr_data_xgb:
    fig, ax = plt.subplots(figsize=(8, 6))

    # For PR curves: interpolate over recall axis
    common_rec = np.linspace(0, 1, 200)
    precs_lr_interp = []
    precs_xgb_interp = []
    for rec, prec, _ in fold_pr_data_lr:
        # PR curve recall is decreasing; flip for interp
        precs_lr_interp.append(np.interp(common_rec, rec[::-1], prec[::-1]))
    for rec, prec, _ in fold_pr_data_xgb:
        precs_xgb_interp.append(np.interp(common_rec, rec[::-1], prec[::-1]))

    mean_prec_lr = np.mean(precs_lr_interp, axis=0)
    std_prec_lr = np.std(precs_lr_interp, axis=0)
    mean_prec_xgb = np.mean(precs_xgb_interp, axis=0)
    std_prec_xgb = np.std(precs_xgb_interp, axis=0)

    aps_lr = [a for _, _, a in fold_pr_data_lr]
    aps_xgb = [a for _, _, a in fold_pr_data_xgb]

    ax.plot(common_rec, mean_prec_lr, color="steelblue", lw=2,
            label=f"LR mean AP={np.mean(aps_lr):.3f}±{np.std(aps_lr):.3f}")
    ax.fill_between(common_rec, mean_prec_lr - std_prec_lr, mean_prec_lr + std_prec_lr,
                    alpha=0.2, color="steelblue")
    ax.plot(common_rec, mean_prec_xgb, color="darkorange", lw=2,
            label=f"XGB mean AP={np.mean(aps_xgb):.3f}±{np.std(aps_xgb):.3f}")
    ax.fill_between(common_rec, mean_prec_xgb - std_prec_xgb, mean_prec_xgb + std_prec_xgb,
                    alpha=0.2, color="darkorange")
    ax.axhline(0.1, color="gray", linestyle="--", lw=1, label="Baseline (≈10% class rate)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Mean Precision-Recall Curves ± 1 Std: LR vs XGBoost (10-fold)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    save_fig(fig, "precision_recall_curves.png")

# ---- Plot 3: Calibration reliability diagram ----
if fold_proba_lr and fold_proba_xgb and fold_labels:
    all_proba_lr = np.concatenate(fold_proba_lr)
    all_proba_xgb = np.concatenate(fold_proba_xgb)
    all_labels = np.concatenate(fold_labels)

    n_bins_cal = 10
    fig, ax = plt.subplots(figsize=(7, 6))

    for proba, label, color, name in [
        (all_proba_lr, all_labels, "steelblue", "LR"),
        (all_proba_xgb, all_labels, "darkorange", "XGB"),
    ]:
        bin_edges = np.linspace(0, 1, n_bins_cal + 1)
        bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_actual = []
        bin_pred = []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (proba >= lo) & (proba < hi)
            if mask.sum() > 0:
                bin_actual.append(label[mask].mean())
                bin_pred.append(proba[mask].mean())
            else:
                bin_actual.append(float("nan"))
                bin_pred.append(float("nan"))

        bin_pred_arr = np.array(bin_pred)
        bin_actual_arr = np.array(bin_actual)
        valid = np.isfinite(bin_pred_arr) & np.isfinite(bin_actual_arr)
        ax.plot(bin_pred_arr[valid], bin_actual_arr[valid], "o-", color=color, label=name, lw=1.5, ms=6)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual spike fraction")
    ax.set_title("Calibration Reliability Diagram: LR vs XGBoost")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 0.6])
    ax.set_ylim([0, 0.6])
    save_fig(fig, "calibration_reliability_diagram.png")

# ---- Plot 4: Feature importance LR ----
fi_lr = clf_lr_final.feature_importances_
sorted_fi_lr = sorted(fi_lr.items(), key=lambda x: x[1], reverse=True)
names_lr, vals_lr = zip(*sorted_fi_lr)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(names_lr)), vals_lr, color="steelblue", alpha=0.85)
ax.set_xticks(range(len(names_lr)))
ax.set_xticklabels(names_lr, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("|coefficient| / sum(|coef|)")
ax.set_title("Logistic Regression Feature Importances (|coef| normalised)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "feature_importance_lr.png")

# ---- Plot 5: Feature importance XGBoost ----
fi_xgb = clf_xgb_final.feature_importances_
sorted_fi_xgb = sorted(fi_xgb.items(), key=lambda x: x[1], reverse=True)
names_xgb, vals_xgb = zip(*sorted_fi_xgb)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(names_xgb)), vals_xgb, color="darkorange", alpha=0.85)
ax.set_xticks(range(len(names_xgb)))
ax.set_xticklabels(names_xgb, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Gain-normalised importance")
ax.set_title("XGBoost Feature Importances (gain-normalised)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "feature_importance_xgb.png")

# ---- Plot 6: Spike probability time series (best fold) ----
if best_fold_data:
    ds_arr = best_fold_data["ds"]
    price_arr = best_fold_data["price"]
    prob_lr_arr = best_fold_data["proba_lr"]
    prob_xgb_arr = best_fold_data["proba_xgb"]
    y_test_arr = best_fold_data["y_test"]
    fold_thr = best_fold_data["fold_threshold"]

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.plot(range(len(price_arr)), price_arr, color="black", lw=1.5, label="Actual price", alpha=0.7)
    ax1.axhline(fold_thr, color="gray", linestyle="--", lw=1, label=f"θ={fold_thr:.0f} EUR/MWh")
    spike_hours = np.where(y_test_arr == 1)[0]
    if len(spike_hours) > 0:
        ax1.scatter(spike_hours, price_arr[spike_hours], color="red", s=40, zorder=5, label="Spike hours")
    ax1.set_ylabel("Price (EUR/MWh)", fontsize=10)
    ax1.set_xlabel("Hour offset from forecast origin")

    ax2.plot(range(len(prob_lr_arr)), prob_lr_arr, color="steelblue", lw=1.5, linestyle="-", label="LR p̂")
    ax2.plot(range(len(prob_xgb_arr)), prob_xgb_arr, color="darkorange", lw=1.5, linestyle="-", label="XGB p̂")
    ax2.set_ylabel("P̂(spike)", fontsize=10)
    ax2.set_ylim([0, 1])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    fig.suptitle(f"Spike Probability vs Actual Price — Best Fold (fold {best_fold_idx}, XGB AUROC={best_fold_auroc_xgb:.3f})")
    plt.tight_layout()
    save_fig(fig, "spike_probability_time_series.png")

# ---- Plot 7: Hourly spike probability profile ----
valid_mask_all = np.isfinite(proba_lr_all) & np.isfinite(proba_xgb_all)
hours_valid = hours_all[valid_mask_all]
proba_lr_valid = proba_lr_all[valid_mask_all]
proba_xgb_valid = proba_xgb_all[valid_mask_all]

hour_mean_lr = [proba_lr_valid[hours_valid == h].mean() if (hours_valid == h).any() else 0.0 for h in range(24)]
hour_mean_xgb = [proba_xgb_valid[hours_valid == h].mean() if (hours_valid == h).any() else 0.0 for h in range(24)]

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(24)
width = 0.35
ax.bar(x - width / 2, hour_mean_lr, width, label="LR mean p̂", color="steelblue", alpha=0.85)
ax.bar(x + width / 2, hour_mean_xgb, width, label="XGB mean p̂", color="darkorange", alpha=0.85)
ax.set_xlabel("Hour of day (UTC)")
ax.set_ylabel("Mean P̂(spike)")
ax.set_title("Mean Predicted Spike Probability by Hour-of-Day")
ax.set_xticks(range(24))
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "hourly_spike_probability_profile.png")

# ---- Plot 8: Fold-level AUROC and AP ----
fold_nums_valid = [r["fold"] for r in valid_folds]
aurocs_lr_folds = [r["auroc_lr"] for r in valid_folds]
aurocs_xgb_folds = [r["auroc_xgb"] for r in valid_folds]
aps_lr_folds = [r["ap_lr"] for r in valid_folds]
aps_xgb_folds = [r["ap_xgb"] for r in valid_folds]

if valid_folds:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fold-Level Classifier Metrics: LR vs XGBoost", fontsize=13)

    x = np.arange(len(fold_nums_valid))
    w = 0.35
    ax = axes[0]
    ax.bar(x - w / 2, aurocs_lr_folds, w, label=f"LR (mean={mean_auroc_lr:.3f})", color="steelblue", alpha=0.85)
    ax.bar(x + w / 2, aurocs_xgb_folds, w, label=f"XGB (mean={mean_auroc_xgb:.3f})", color="darkorange", alpha=0.85)
    ax.axhline(HARD_STOP_AUROC, color="red", linestyle="--", lw=1.5, label=f"Hard stop ({HARD_STOP_AUROC})")
    ax.axhline(0.5, color="gray", linestyle=":", lw=1, label="Random (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{n}" for n in fold_nums_valid], fontsize=8)
    ax.set_ylabel("AUROC")
    ax.set_title("AUROC by Fold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0, 1])

    ax = axes[1]
    ax.bar(x - w / 2, aps_lr_folds, w, label=f"LR (mean={mean_ap_lr:.3f})", color="steelblue", alpha=0.85)
    ax.bar(x + w / 2, aps_xgb_folds, w, label=f"XGB (mean={mean_ap_xgb:.3f})", color="darkorange", alpha=0.85)
    ax.axhline(0.1, color="gray", linestyle=":", lw=1, label="Baseline (≈10%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"F{n}" for n in fold_nums_valid], fontsize=8)
    ax.set_ylabel("Average Precision")
    ax.set_title("Average Precision by Fold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim([0, 1])

    plt.tight_layout()
    save_fig(fig, "fold_level_metrics.png")

# ---------------------------------------------------------------------------
# Step 8: Write summary.md
# ---------------------------------------------------------------------------
print("\n=== Step 8: Write summary.md ===")

hard_stop_note = (
    "**HARD STOP TRIGGERED** — XGBoost AUROC < 0.65. "
    "Spike signal too weak. Consider adding net_import_da or price_rolling7d_da before iter 2."
    if hard_stop else
    "Hard stop NOT triggered — XGBoost AUROC >= 0.65. Spike signal is learnable."
)

# Build fold table
fold_table_rows = []
for r in fold_results:
    fold_table_rows.append(
        f"| {r['fold']} | {r['n_train']:,} | {r['n_spikes']}/{r['n_test']} "
        f"| {r['fold_threshold']:.1f} "
        f"| {r['auroc_lr']:.4f} | {r['auroc_xgb']:.4f} "
        f"| {r['ap_lr']:.4f} | {r['ap_xgb']:.4f} "
        f"| {r['brier_lr']:.4f} | {r['brier_xgb']:.4f} "
        f"| {r['prec_top10_lr']:.4f} | {r['prec_top10_xgb']:.4f} |"
    )

# LR feature importances sorted
fi_lr_sorted = sorted(clf_lr_final.feature_importances_.items(), key=lambda x: x[1], reverse=True)
fi_xgb_sorted = sorted(clf_xgb_final.feature_importances_.items(), key=lambda x: x[1], reverse=True)

summary = f"""# Spike Iter 01 — Spike Classifier: LR vs XGBoost

**Date:** {datetime.now(tz=timezone.utc).isoformat()}
**Results dir:** {OUT_DIR}

## Configuration
- Model types: LogisticRegressionCV, XGBClassifier
- Rolling window: {ROLLING_WINDOW_HOURS} hours (90 days)
- Threshold quantile: {THRESHOLD_QUANTILE:.0%}
- Folds: {len(test_timestamps)} walk-forward, spaced {TEST_FREQUENCY_DAYS} days
- Valid folds (with spikes in test window): {len(valid_folds)}
- Features: {FEATURE_COLS}

## Aggregate Metrics

| Metric | LR | XGBoost |
|---|---|---|
| AUROC | {mean_auroc_lr:.4f} ± {std_auroc_lr:.4f} | {mean_auroc_xgb:.4f} ± {std_auroc_xgb:.4f} |
| Average Precision | {mean_ap_lr:.4f} ± {std_ap_lr:.4f} | {mean_ap_xgb:.4f} ± {std_ap_xgb:.4f} |
| Brier Score | {mean_brier_lr:.4f} | {mean_brier_xgb:.4f} |
| Precision@Top-10% | {mean_p10_lr:.4f} | {mean_p10_xgb:.4f} |

## Fold-Level Metrics

| Fold | Train | Spikes | θ (EUR/MWh) | AUROC_LR | AUROC_XGB | AP_LR | AP_XGB | Brier_LR | Brier_XGB | P@10%_LR | P@10%_XGB |
|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(fold_table_rows)}

## Hard Stop Check
{hard_stop_note}

## LR Feature Importances (|coef| / sum)
{chr(10).join(f"  - {k}: {v:.4f}" for k, v in fi_lr_sorted)}

## XGBoost Feature Importances (gain)
{chr(10).join(f"  - {k}: {v:.4f}" for k, v in fi_xgb_sorted)}

## Plots Saved
{chr(10).join(f"  - {p}" for p in SAVED_PLOTS)}
"""

(OUT_DIR / "summary.md").write_text(summary.strip() + "\n")
print(f"  Saved: {OUT_DIR / 'summary.md'}")

# ---------------------------------------------------------------------------
# Final output
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"  LR:  AUROC={mean_auroc_lr:.4f}±{std_auroc_lr:.4f}  AP={mean_ap_lr:.4f}  Brier={mean_brier_lr:.4f}  P@10%={mean_p10_lr:.4f}")
print(f"  XGB: AUROC={mean_auroc_xgb:.4f}±{std_auroc_xgb:.4f}  AP={mean_ap_xgb:.4f}  Brier={mean_brier_xgb:.4f}  P@10%={mean_p10_xgb:.4f}")
print(f"  Hard stop triggered: {hard_stop}")
print(f"\nResults saved to: {OUT_DIR}")
print(f"Plots saved ({len(SAVED_PLOTS)}): {SAVED_PLOTS}")
