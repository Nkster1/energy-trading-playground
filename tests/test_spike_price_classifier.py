"""Tests for SpikePriceClassifier.

Checks:
- predict_proba returns values in [0, 1]
- threshold_ is positive
- fitting on small synthetic data doesn't crash
- class balance in labels is roughly 10% (rolling p90 threshold logic)
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from energy_trading.merit_order.spike_price_classifier import SpikePriceClassifier


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_df(n: int = 5000, seed: int = 42) -> pl.DataFrame:
    """Create a synthetic time-series DataFrame with price and features."""
    rng = np.random.default_rng(seed)

    # Price: mostly normal with occasional spikes (heavy-tailed)
    base_price = 50.0 + rng.normal(0, 20, size=n)
    spike_mask = rng.uniform(0, 1, size=n) < 0.08  # ~8% spikes
    base_price[spike_mask] += rng.uniform(80, 200, size=spike_mask.sum())

    # Features (all 24h-lagged by convention — synthetic)
    residual_demand_da = rng.normal(20000, 5000, size=n)
    wind_speed_100m_da = rng.uniform(2, 15, size=n)
    cloudcover_da = rng.uniform(0, 100, size=n)
    hours = np.arange(n) % 24
    doys = (np.arange(n) // 24) % 365 + 1
    dows = (np.arange(n) // 24) % 7
    sin_hour = np.sin(2 * np.pi * hours / 24)
    cos_hour = np.cos(2 * np.pi * hours / 24)
    sin_doy = np.sin(2 * np.pi * doys / 365.25)
    cos_doy = np.cos(2 * np.pi * doys / 365.25)
    dow_sin = np.sin(2 * np.pi * dows / 7)
    dow_cos = np.cos(2 * np.pi * dows / 7)
    residual_demand_rolling7d_da = rng.normal(20000, 2000, size=n)

    return pl.DataFrame({
        "price": base_price,
        "residual_demand_da": residual_demand_da,
        "wind_speed_100m_da": wind_speed_100m_da,
        "cloudcover_da": cloudcover_da,
        "sin_hour": sin_hour,
        "cos_hour": cos_hour,
        "sin_doy": sin_doy,
        "cos_doy": cos_doy,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "residual_demand_rolling7d_da": residual_demand_rolling7d_da,
    })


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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ["logistic", "xgboost"])
def test_fit_does_not_crash(model_type: str) -> None:
    """Fitting on synthetic data should complete without error."""
    df = _make_synthetic_df(n=3000)
    clf = SpikePriceClassifier(model_type=model_type)
    clf.fit(df, price_col="price", feature_cols=FEATURE_COLS)
    assert clf.is_fitted


@pytest.mark.parametrize("model_type", ["logistic", "xgboost"])
def test_predict_proba_range(model_type: str) -> None:
    """predict_proba should return values in [0, 1] for all valid rows."""
    df = _make_synthetic_df(n=3000)
    train = df.head(2000)
    test = df.tail(1000)

    clf = SpikePriceClassifier(model_type=model_type)
    clf.fit(train, price_col="price", feature_cols=FEATURE_COLS)
    proba = clf.predict_proba(test, feature_cols=FEATURE_COLS)

    assert proba.shape == (1000,)
    valid = proba[~np.isnan(proba)]
    assert len(valid) > 0, "All predictions are NaN"
    assert float(valid.min()) >= 0.0, f"Min probability {valid.min()} < 0"
    assert float(valid.max()) <= 1.0, f"Max probability {valid.max()} > 1"


@pytest.mark.parametrize("model_type", ["logistic", "xgboost"])
def test_threshold_is_positive(model_type: str) -> None:
    """threshold_ should be a positive float after fitting."""
    df = _make_synthetic_df(n=3000)
    clf = SpikePriceClassifier(model_type=model_type)
    clf.fit(df, price_col="price", feature_cols=FEATURE_COLS)
    assert clf.threshold_ > 0.0, f"threshold_ = {clf.threshold_} should be positive"


def test_threshold_not_accessible_before_fit() -> None:
    """Accessing threshold_ before fit should raise RuntimeError."""
    clf = SpikePriceClassifier(model_type="logistic")
    with pytest.raises(RuntimeError):
        _ = clf.threshold_


def test_predict_proba_not_accessible_before_fit() -> None:
    """predict_proba before fit should raise RuntimeError."""
    df = _make_synthetic_df(n=100)
    clf = SpikePriceClassifier(model_type="logistic")
    with pytest.raises(RuntimeError):
        clf.predict_proba(df, feature_cols=FEATURE_COLS)


def test_class_balance_approximately_10_percent() -> None:
    """Rolling p90 threshold should produce ≈10% spike labels.

    With a 90-day rolling p90 (2160h window), roughly 10% of hours should
    be labeled as spikes by construction. We allow 5%–20% for the synthetic
    data (which has a smaller window due to limited data length).
    """
    df = _make_synthetic_df(n=5000)
    clf = SpikePriceClassifier(
        model_type="logistic",
        rolling_window_hours=500,  # smaller window for synthetic test
        threshold_quantile=0.90,
    )
    # Compute rolling threshold manually
    theta = SpikePriceClassifier.compute_rolling_threshold(
        df["price"],
        rolling_window_hours=500,
        threshold_quantile=0.90,
        shift_hours=24,
    ).to_numpy()

    price_np = df["price"].to_numpy()
    valid = np.isfinite(theta)
    labels = (price_np[valid] > theta[valid]).astype(int)
    spike_rate = labels.mean()

    # With rolling p90, the spike rate should be close to 10% — allow generous range
    assert 0.05 <= spike_rate <= 0.20, (
        f"Spike rate {spike_rate:.3f} outside expected [5%, 20%] range. "
        "Rolling p90 threshold may not be working correctly."
    )


@pytest.mark.parametrize("model_type", ["logistic", "xgboost"])
def test_feature_importances_sum_to_one(model_type: str) -> None:
    """Feature importances should sum to approximately 1.0."""
    df = _make_synthetic_df(n=3000)
    clf = SpikePriceClassifier(model_type=model_type)
    clf.fit(df, price_col="price", feature_cols=FEATURE_COLS)
    importances = clf.feature_importances_

    assert set(importances.keys()) == set(FEATURE_COLS)
    total = sum(importances.values())
    assert abs(total - 1.0) < 0.01, f"Importances sum to {total}, expected ~1.0"


def test_invalid_model_type_raises() -> None:
    """Invalid model_type should raise ValueError at construction."""
    with pytest.raises(ValueError, match="model_type"):
        SpikePriceClassifier(model_type="random_forest")
