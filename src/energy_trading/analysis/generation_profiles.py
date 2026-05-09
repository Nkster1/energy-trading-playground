"""
Generation profile statistics — tidy long-format aggregations for plant generation data.

Pure descriptive statistics; no forecasting state. Used by merit-order iter 3.
"""

from __future__ import annotations

from typing import Literal

import polars as pl


def compute_generation_profiles(
    df: pl.DataFrame,
    plant_cols: list[str],
    groupby: Literal["year_week", "year_hour", "hour"],
) -> pl.DataFrame:
    """Compute generation statistics for each plant column, grouped by the requested level.

    Parameters
    ----------
    df:
        DataFrame containing the plant generation columns. Must contain a ``timestamp``
        column of type Datetime (UTC or timezone-naive).
    plant_cols:
        Names of the generation columns to aggregate (e.g. ``["gen_solar", "gen_wind_onshore"]``).
    groupby:
        Level of aggregation:
        - ``"year_week"``  — year × ISO week-of-year (1–53)
        - ``"year_hour"``  — year × hour-of-day (0–23)
        - ``"hour"``       — hour-of-day only (collapsed across all years)

    Returns
    -------
    pl.DataFrame
        Long-format DataFrame with columns:
        ``plant``, ``groupby_level``, ``period_value``, ``statistic``, ``value``.

        ``period_value`` is a string encoding of the groupby key:
        - year_week  → ``"YYYY-WW"``  (e.g. ``"2022-12"``)
        - year_hour  → ``"YYYY-HH"``  (e.g. ``"2022-14"``)
        - hour       → ``"HH"``       (e.g. ``"14"``)
    """
    ts_col = "timestamp"
    if ts_col not in df.columns:
        raise ValueError(f"DataFrame must contain a '{ts_col}' column.")

    # Extract grouping keys
    if groupby == "year_week":
        working = df.with_columns(
            pl.col(ts_col).dt.year().alias("_year"),
            pl.col(ts_col).dt.week().alias("_week"),
        )
        group_keys = ["_year", "_week"]
    elif groupby == "year_hour":
        working = df.with_columns(
            pl.col(ts_col).dt.year().alias("_year"),
            pl.col(ts_col).dt.hour().alias("_hour"),
        )
        group_keys = ["_year", "_hour"]
    elif groupby == "hour":
        working = df.with_columns(
            pl.col(ts_col).dt.hour().alias("_hour"),
        )
        group_keys = ["_hour"]
    else:
        raise ValueError(f"Unknown groupby: {groupby!r}. Must be 'year_week', 'year_hour', or 'hour'.")

    statistics = ["mean", "std", "p10", "p25", "p50", "p75", "p90"]

    records: list[dict] = []

    for plant in plant_cols:
        if plant not in working.columns:
            continue

        # Build aggregations
        agg_exprs = [
            pl.col(plant).mean().alias("mean"),
            pl.col(plant).std().alias("std"),
            pl.col(plant).quantile(0.10).alias("p10"),
            pl.col(plant).quantile(0.25).alias("p25"),
            pl.col(plant).quantile(0.50).alias("p50"),
            pl.col(plant).quantile(0.75).alias("p75"),
            pl.col(plant).quantile(0.90).alias("p90"),
        ]

        agg = working.group_by(group_keys).agg(agg_exprs).sort(group_keys)

        # Convert each row to long format
        for row in agg.iter_rows(named=True):
            if groupby == "year_week":
                period_value = f"{row['_year']:04d}-{row['_week']:02d}"
            elif groupby == "year_hour":
                period_value = f"{row['_year']:04d}-{row['_hour']:02d}"
            else:  # hour
                period_value = f"{row['_hour']:02d}"

            for stat in statistics:
                records.append(
                    {
                        "plant": plant,
                        "groupby_level": groupby,
                        "period_value": period_value,
                        "statistic": stat,
                        "value": row[stat],
                    }
                )

    return pl.DataFrame(records, schema={
        "plant": pl.Utf8,
        "groupby_level": pl.Utf8,
        "period_value": pl.Utf8,
        "statistic": pl.Utf8,
        "value": pl.Float64,
    })
