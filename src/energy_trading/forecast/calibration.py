"""Rolling-origin calibration utilities for stochastic forecast generation."""

from collections.abc import Callable
from datetime import datetime
from typing import Any

import polars as pl

from energy_trading.forecast.models.base import ForecastResult, IForecaster

CovariateProvider = Callable[[datetime, pl.DataFrame, pl.DataFrame], pl.DataFrame | None]
ForecasterFactory = Callable[[], IForecaster]


def collect_rolling_origin_residuals(
    forecaster_factory: ForecasterFactory,
    data: pl.DataFrame,
    *,
    initial_train_size: int,
    horizon: int,
    step_size: int = 1,
    max_origins: int | None = None,
    quantity_name: str = "price",
    covariate_provider: CovariateProvider | None = None,
) -> pl.DataFrame:
    """Collect out-of-sample forecast residuals from an expanding-window backtest.

    Args:
        forecaster_factory: Callable returning a fresh, unfitted forecaster for each origin.
        data: Time-sorted or unsorted frame containing ``ds`` and the target column.
        initial_train_size: Number of rows used for the first training window.
        horizon: Forecast horizon per origin.
        step_size: Number of rows between forecast origins.
        max_origins: Optional cap on the number of origins to evaluate.
        quantity_name: Target column to compare against predictions.
        covariate_provider: Optional callback returning future covariates for the origin.
            The callback receives ``(origin_ds, train_df, future_df)``. To preserve
            no-time-travel discipline, it should return only covariates that would have
            been known or forecasted at ``origin_ds``.

    Returns:
        Polars DataFrame with one row per forecast origin and horizon.
    """
    _validate_rolling_origin_inputs(data, initial_train_size, horizon, step_size, quantity_name)

    sorted_data = data.sort("ds")
    rows: list[dict[str, Any]] = []
    last_origin_start = len(sorted_data) - horizon
    for n_origins, origin_start in enumerate(range(initial_train_size, last_origin_start + 1, step_size)):
        if max_origins is not None and n_origins >= max_origins:
            break

        train_df = sorted_data.slice(0, origin_start)
        future_df = sorted_data.slice(origin_start, horizon)
        origin_ds = train_df["ds"].max()

        forecaster = forecaster_factory()
        forecaster.fit(train_df)
        covariates = covariate_provider(origin_ds, train_df, future_df) if covariate_provider is not None else None
        forecast = forecaster.predict(horizon=horizon, covariates=covariates)

        rows.extend(_residual_rows(origin_ds, future_df, forecast, quantity_name))

    if not rows:
        return _empty_residual_frame()

    return pl.DataFrame(rows).sort(["origin_ds", "horizon"])


def _validate_rolling_origin_inputs(
    data: pl.DataFrame,
    initial_train_size: int,
    horizon: int,
    step_size: int,
    quantity_name: str,
) -> None:
    if "ds" not in data.columns:
        raise ValueError("data must have a 'ds' column")
    if quantity_name not in data.columns:
        raise ValueError(f"data must have a '{quantity_name}' column")
    if initial_train_size <= 0:
        raise ValueError("initial_train_size must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if len(data) < initial_train_size + horizon:
        raise ValueError(
            "data must contain at least initial_train_size + horizon rows "
            f"({initial_train_size + horizon}), got {len(data)}"
        )


def _residual_rows(
    origin_ds: datetime,
    future_df: pl.DataFrame,
    forecast: ForecastResult,
    quantity_name: str,
) -> list[dict[str, Any]]:
    if len(forecast.forecast_df) != len(future_df):
        raise ValueError(
            "forecast horizon length does not match future data length: "
            f"{len(forecast.forecast_df)} != {len(future_df)}"
        )
    if quantity_name not in forecast.forecast_df.columns:
        raise ValueError(f"forecast must contain '{quantity_name}' column")

    actuals = future_df[quantity_name].to_list()
    target_ds = future_df["ds"].to_list()
    predictions = forecast.forecast_df[quantity_name].to_list()

    origin_dt = _to_python_datetime(origin_ds)
    rows = []
    for index, (target, actual, prediction) in enumerate(zip(target_ds, actuals, predictions, strict=True), start=1):
        target_dt = _to_python_datetime(target)
        rows.append({
            "origin_ds": origin_dt,
            "target_ds": target_dt,
            "horizon": index,
            "actual": float(actual),
            "prediction": float(prediction),
            "residual": float(actual - prediction),
            "model_name": forecast.model_name,
            "quantity_name": quantity_name,
            "origin_hour": origin_dt.hour,
            "origin_dow": origin_dt.weekday(),
            "target_hour": target_dt.hour,
            "target_dow": target_dt.weekday(),
            "month": target_dt.month,
        })
    return rows


def _to_python_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    raise TypeError(f"Expected datetime-like value, got {type(value)!r}")


def _empty_residual_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "origin_ds": pl.Datetime,
            "target_ds": pl.Datetime,
            "horizon": pl.Int64,
            "actual": pl.Float64,
            "prediction": pl.Float64,
            "residual": pl.Float64,
            "model_name": pl.Utf8,
            "quantity_name": pl.Utf8,
            "origin_hour": pl.Int64,
            "origin_dow": pl.Int64,
            "target_hour": pl.Int64,
            "target_dow": pl.Int64,
            "month": pl.Int64,
        }
    )
