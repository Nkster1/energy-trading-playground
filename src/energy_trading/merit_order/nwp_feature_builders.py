"""
NWP feature builders for renewable generation forecasting.

All NWP features are shifted 24h (suffix ``_da``, for "day-ahead") to prevent
look-ahead leakage. The ``_da`` suffix is the canonical signal that a feature
is safe to use as a predictor without violating the no-time-travel constraint.

The feature builders follow the standard signature used by RidgeForecaster and
RandomForestForecaster:

    feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame

The input ``df`` must already contain the NWP columns as a result of a join
with the NWP parquet **before** calling ForecastValidator. The 24h shift is
applied inside these builders.

Usage pattern:
    # 1. Join market data with NWP parquet on UTC hour before validation
    # 2. Pass feature_builder to RidgeForecaster / RandomForestForecaster
    # 3. ForecastValidator slices train/test from the joined DataFrame
"""

from __future__ import annotations

import numpy as np
import polars as pl


# ---------------------------------------------------------------------------
# Base solar feature builder (no NWP — daily/annual cycles + target lags)
# ---------------------------------------------------------------------------


def base_solar_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Build base features for solar absolute MW forecasting.

    No NWP variables — this is the baseline for comparison.

    Features:
        hour_sin, hour_cos  — cyclic hour-of-day  (captures daily cycle)
        doy_sin, doy_cos    — cyclic day-of-year   (captures annual seasonality)
        lag_24              — lag-24h target       (daily regime persistence)
        lag_168             — lag-168h target      (weekly pattern)
        rolling_7d_mean     — 7-day trailing mean  (recent level)
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
    )


# ---------------------------------------------------------------------------
# Solar NWP feature builder (base + cloud cover + radiation, 24h-lagged)
# ---------------------------------------------------------------------------


def solar_nwp_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Build NWP-augmented features for solar absolute MW forecasting.

    All NWP features are shifted 24h (``_da`` suffix) to prevent look-ahead
    leakage. The input ``df`` must contain columns:
        cloudcover, direct_radiation, diffuse_radiation

    No-time-travel guarantee: cloudcover_da[t] == cloudcover[t-24], so it
    represents what a perfect day-ahead NWP forecast would have provided at
    the forecast origin (10:00 the day before delivery).

    Features returned:
        Base features (same as base_solar_feature_builder):
            hour_sin, hour_cos, doy_sin, doy_cos,
            lag_24, lag_168, rolling_7d_mean
        NWP features (24h-shifted):
            cloudcover_da, direct_radiation_da, diffuse_radiation_da
        Interaction terms (for linear model cross-effects):
            cloudcover_da_x_hour_sin    = cloudcover_da × hour_sin
            cloudcover_da_x_hour_cos    = cloudcover_da × hour_cos
            direct_radiation_da_x_doy_sin = direct_radiation_da × doy_sin
            direct_radiation_da_x_doy_cos = direct_radiation_da × doy_cos
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    # Base temporal features
    df = df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(24).alias("lag_24"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=168).alias("rolling_7d_mean"),
        # NWP 24h-shifted features (day-ahead, _da suffix)
        pl.col("cloudcover").shift(24).alias("cloudcover_da"),
        pl.col("direct_radiation").shift(24).alias("direct_radiation_da"),
        pl.col("diffuse_radiation").shift(24).alias("diffuse_radiation_da"),
    )

    # Interaction terms (computed after the shift columns are available)
    df = df.with_columns(
        (pl.col("cloudcover_da") * pl.col("hour_sin")).alias("cloudcover_da_x_hour_sin"),
        (pl.col("cloudcover_da") * pl.col("hour_cos")).alias("cloudcover_da_x_hour_cos"),
        (pl.col("direct_radiation_da") * pl.col("doy_sin")).alias("direct_radiation_da_x_doy_sin"),
        (pl.col("direct_radiation_da") * pl.col("doy_cos")).alias("direct_radiation_da_x_doy_cos"),
    )

    return df


# ---------------------------------------------------------------------------
# Wind base feature builder (no NWP — lags + annual/diurnal cycles)
# ---------------------------------------------------------------------------


def wind_base_feature_builder(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Build base features for wind absolute MW forecasting (no NWP).

    Uses longer lags than solar (48h, 72h, 168h) and a 72h rolling mean to
    capture multi-day wind regimes.  No NWP — this is the baseline for comparison.

    Features:
        hour_sin, hour_cos  — cyclic hour-of-day  (diurnal sea-breeze effects)
        doy_sin, doy_cos    — cyclic day-of-year   (annual seasonality)
        lag_48              — lag-48h target       (2-day wind persistence)
        lag_72              — lag-72h target       (3-day synoptic pattern)
        lag_168             — lag-168h target      (weekly pattern)
        rolling_72h_mean    — 72h trailing mean    (recent wind-regime level)
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    return df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(48).alias("lag_48"),
        y.shift(72).alias("lag_72"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=72).alias("rolling_72h_mean"),
    )


# ---------------------------------------------------------------------------
# Wind onshore NWP feature builder (DE_LU NWP columns)
# ---------------------------------------------------------------------------


def wind_nwp_feature_builder_onshore(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """NWP-augmented features for wind_onshore absolute MW forecasting.

    Uses DE_LU NWP columns (wind_speed_100m, wind_direction_100m, surface_pressure).
    All NWP features are 24h-shifted (_da suffix) to prevent look-ahead leakage.

    No-time-travel guarantee: all _da columns are shift(24), so for a forecast
    made at hour T, the NWP features represent what was known 24h before delivery.

    Features:
        Base features (same as wind_base_feature_builder):
            hour_sin, hour_cos, doy_sin, doy_cos,
            lag_48, lag_72, lag_168, rolling_72h_mean
        NWP features (24h-shifted, from DE_LU NWP parquet):
            wind_speed_100m_da          — 24h-lagged 100m wind speed (m/s)
            wind_speed_100m_da_cubed    — cubic term (power curve: P ∝ v³ below rated)
            wind_dir_sin_da             — sin(wind_direction_100m * pi/180), 24h-lagged
            wind_dir_cos_da             — cos(wind_direction_100m * pi/180), 24h-lagged
            surface_pressure_da         — 24h-lagged surface pressure (hPa, air density proxy)

    The input ``df`` must contain columns:
        wind_speed_100m, wind_direction_100m, surface_pressure
    (from a join with data/nwp/open_meteo_DE_LU_2019_2025.parquet).
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    # Base temporal features
    df = df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(48).alias("lag_48"),
        y.shift(72).alias("lag_72"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=72).alias("rolling_72h_mean"),
        # NWP 24h-shifted features (day-ahead, _da suffix)
        pl.col("wind_speed_100m").shift(24).alias("wind_speed_100m_da"),
        (pl.col("wind_direction_100m") * np.pi / 180.0).shift(24).sin().alias("wind_dir_sin_da"),
        (pl.col("wind_direction_100m") * np.pi / 180.0).shift(24).cos().alias("wind_dir_cos_da"),
        pl.col("surface_pressure").shift(24).alias("surface_pressure_da"),
    )

    # Cubic wind speed term (power curve: P ∝ v³ below rated speed)
    df = df.with_columns(
        (pl.col("wind_speed_100m_da") ** 3).alias("wind_speed_100m_da_cubed"),
    )

    return df


# ---------------------------------------------------------------------------
# Wind offshore NWP feature builder (North Sea NWP columns, prefixed nwp_ns_)
# ---------------------------------------------------------------------------


def wind_nwp_feature_builder_offshore(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """NWP-augmented features for wind_offshore absolute MW forecasting.

    Uses North Sea NWP columns (prefixed nwp_ns_ after join).
    All NWP features are 24h-shifted (_da suffix) to prevent look-ahead leakage.

    Features:
        Base features (same as wind_base_feature_builder):
            hour_sin, hour_cos, doy_sin, doy_cos,
            lag_48, lag_72, lag_168, rolling_72h_mean
        NWP features (24h-shifted, from North Sea NWP parquet):
            nwp_ns_wind_speed_100m_da          — 24h-lagged North Sea 100m wind speed (m/s)
            nwp_ns_wind_speed_100m_da_cubed    — cubic term (power curve nonlinearity)
            nwp_ns_wind_dir_sin_da             — sin(wind_direction_100m * pi/180), 24h-lagged
            nwp_ns_wind_dir_cos_da             — cos(wind_direction_100m * pi/180), 24h-lagged
            nwp_ns_surface_pressure_da         — 24h-lagged surface pressure (hPa)

    The input ``df`` must contain columns:
        nwp_ns_wind_speed_100m, nwp_ns_wind_direction_100m, nwp_ns_surface_pressure
    (from a join with data/nwp/open_meteo_north_sea_2019_2025.parquet, columns prefixed nwp_ns_).
    """
    y = pl.col(target_col)
    ds = pl.col("ds")

    hour = ds.dt.hour().cast(pl.Float64)
    doy = ds.dt.ordinal_day().cast(pl.Float64)

    # Base temporal features
    df = df.with_columns(
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        y.shift(48).alias("lag_48"),
        y.shift(72).alias("lag_72"),
        y.shift(168).alias("lag_168"),
        y.rolling_mean(window_size=72).alias("rolling_72h_mean"),
        # NWP 24h-shifted features (day-ahead, _da suffix, North Sea)
        pl.col("nwp_ns_wind_speed_100m").shift(24).alias("nwp_ns_wind_speed_100m_da"),
        (pl.col("nwp_ns_wind_direction_100m") * np.pi / 180.0).shift(24).sin().alias("nwp_ns_wind_dir_sin_da"),
        (pl.col("nwp_ns_wind_direction_100m") * np.pi / 180.0).shift(24).cos().alias("nwp_ns_wind_dir_cos_da"),
        pl.col("nwp_ns_surface_pressure").shift(24).alias("nwp_ns_surface_pressure_da"),
    )

    # Cubic wind speed term (power curve: P ∝ v³ below rated speed)
    df = df.with_columns(
        (pl.col("nwp_ns_wind_speed_100m_da") ** 3).alias("nwp_ns_wind_speed_100m_da_cubed"),
    )

    return df
