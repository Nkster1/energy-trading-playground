"""
Censoring diagnostics for generation columns.

A dispatchable plant is "censored" in the econometric sense: we observe its dispatch,
not its available capacity. When price is high, a dispatchable plant is called on more
(positive correlation of utilisation with price). When price is low, it may be idle.

Renewables, by contrast, are dispatched whenever available (marginal cost ~0), so their
utilisation correlates negatively or negligibly with price.

Main entry point: compute_censoring_correlation()
"""

from __future__ import annotations

import math

import polars as pl


def compute_censoring_correlation(
    df: pl.DataFrame,
    gen_col: str,
    cap_col: str,
    price_col: str = "price",
) -> float:
    """Pearson r between gen/cap utilisation rate and price.

    Returns NaN if:
    - fewer than 30 valid (non-null, finite) observations
    - cap_col is constant zero or all null (no capacity data)
    - std of either variable is ~0

    Parameters
    ----------
    df:
        Polars DataFrame containing gen_col, cap_col, and price_col.
    gen_col:
        Name of the generation column (MW).
    cap_col:
        Name of the capacity column (MW).
    price_col:
        Name of the price column (EUR/MWh). Default "price".

    Returns
    -------
    float
        Pearson correlation coefficient in [-1, 1], or NaN on failure.
    """
    MIN_OBS = 30

    required = [gen_col, cap_col, price_col]
    for col in required:
        if col not in df.columns:
            return float("nan")

    sub = df.select([gen_col, cap_col, price_col]).drop_nulls()

    # Compute utilisation rate; guard against div-by-zero
    sub = sub.with_columns(
        pl.when(pl.col(cap_col) > 0)
        .then(pl.col(gen_col) / pl.col(cap_col))
        .otherwise(None)
        .alias("_util")
    ).drop_nulls(subset=["_util", price_col])

    n = len(sub)
    if n < MIN_OBS:
        return float("nan")

    util_vals = sub["_util"].to_numpy()
    price_vals = sub[price_col].to_numpy()

    util_std = util_vals.std()
    price_std = price_vals.std()

    if util_std < 1e-10 or price_std < 1e-10:
        return float("nan")

    # Pearson r via numpy
    util_mean = util_vals.mean()
    price_mean = price_vals.mean()
    cov = ((util_vals - util_mean) * (price_vals - price_mean)).mean()
    r = cov / (util_std * price_std)

    # Clamp to [-1, 1] to handle floating-point edge cases
    r = max(-1.0, min(1.0, float(r)))

    if math.isnan(r):
        return float("nan")
    return r


def classify_censoring(r: float, threshold: float = 0.15) -> str:
    """Classify a plant as CENSORED, UNCENSORED, or ANTI_CORRELATED based on r.

    Parameters
    ----------
    r:
        Pearson correlation of utilisation rate with price.
    threshold:
        Absolute threshold. Default 0.15.

    Returns
    -------
    str
        "CENSORED"        — r >  threshold  (dispatched more when price high)
        "ANTI_CORRELATED" — r < -threshold  (dispatched more when price low)
        "UNCENSORED"      — |r| <= threshold (weather/base-load driven, not price-responsive)
        "UNKNOWN"         — NaN r
    """
    if math.isnan(r):
        return "UNKNOWN"
    if r > threshold:
        return "CENSORED"
    if r < -threshold:
        return "ANTI_CORRELATED"
    return "UNCENSORED"


def compute_all_censoring_correlations(
    df: pl.DataFrame,
    plant_cols: list[str],
    price_col: str = "price",
    threshold: float = 0.15,
) -> pl.DataFrame:
    """Compute censoring correlations and classifications for all plant columns.

    Parameters
    ----------
    df:
        DataFrame containing gen_* columns, matching cap_* columns, and price.
    plant_cols:
        List of gen_* column names to analyse.
    price_col:
        Price column name.
    threshold:
        Classification threshold for |r|.

    Returns
    -------
    pl.DataFrame
        Columns: plant, r, classification — one row per plant, sorted by r descending.
    """
    from energy_trading.merit_order.plant_taxonomy import gen_to_cap

    records = []
    for gen_col in plant_cols:
        cap_col = gen_to_cap(gen_col)
        r = compute_censoring_correlation(df, gen_col, cap_col, price_col)
        cls = classify_censoring(r, threshold)
        records.append({"plant": gen_col, "r": r, "classification": cls})

    return pl.DataFrame(records).sort("r", descending=True)
