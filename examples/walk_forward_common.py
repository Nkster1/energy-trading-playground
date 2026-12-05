"""Shared helpers for walk-forward example scripts."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import polars as pl
from statsforecast.models import Naive

from energy_trading.forecast.models.base import ForecastResult, IForecaster
from energy_trading.forecast.models.ml.mlforecast_xgboost import (
    MLForecastXGBoost,
    MLForecastXGBoostMultiQuantile,
    MLForecastXGBoostWithPhysics,
    MLForecastXGBoostWithResidualLoad,
)
from energy_trading.forecast.models.statistical.mstl import MSTLForecaster
from energy_trading.forecast.models.statistical.sarimax import SARIMAXForecaster
from energy_trading.forecast.models.statistical.seasonal_naive import SeasonalNaive

DEFAULT_MARKET_DATA_PATH = Path("data/market/DE_LU_market_data_20150101_20251001.parquet")
MODEL_HELP = (
    "Comma-separated model keys: seasonal_naive,mstl,sarimax,perfect,"
    "xgboost,xgboost_quantile,xgboost_tailweight,xgboost_combined,xgboost_multi_quantile,"
    "xgboost_physics,xgboost_residload"
)


@dataclass(frozen=True)
class ForecastRun:
    """One fitted model forecast plus timing metadata."""

    model_key: str
    model_name: str
    result: ForecastResult
    fit_time_s: float
    predict_time_s: float


class PerfectForecast:
    """Oracle benchmark that predicts actual prices. Not a deployable model."""

    model_name = "PerfectForecast(oracle)"

    def __init__(self) -> None:
        self._actual_df: pl.DataFrame | None = None

    def fit(self, _train_df: pl.DataFrame) -> None:
        return None

    def set_actuals(self, actual_df: pl.DataFrame) -> None:
        self._actual_df = actual_df

    def predict(self, horizon: int, covariates: pl.DataFrame | None = None) -> ForecastResult:
        _ = covariates
        if self._actual_df is None:
            raise ValueError("Call set_actuals() before predict()")
        return ForecastResult(
            forecast_df=self._actual_df.head(horizon).select(["ds", "price"]),
            quantity_name="price",
            freq="1h",
            model_name=self.model_name,
            training_time_seconds=0.0,
        )


def load_market_data(path: Path) -> pl.DataFrame:
    """Load local market data and normalize it for forecasters."""
    if not path.exists():
        raise FileNotFoundError(f"Market data not found: {path}")

    if path.suffix == ".parquet":
        raw_df = pl.read_parquet(path)
    elif path.suffix == ".csv":
        raw_df = pl.read_csv(path, try_parse_dates=True)
    else:
        raise ValueError(f"Unsupported data file type: {path}")

    if "timestamp" in raw_df.columns:
        raw_df = raw_df.rename({"timestamp": "ds"})
    elif "ds" not in raw_df.columns:
        raise ValueError("Expected timestamp index/column or ds column")

    if "price" not in raw_df.columns:
        raise ValueError("Expected a price column")

    raw_df = raw_df.with_columns(pl.col("ds").cast(pl.Datetime, strict=False))
    if raw_df.schema["ds"].time_zone is not None:
        raw_df = raw_df.with_columns(pl.col("ds").dt.replace_time_zone(None))

    columns = ["ds", "price"]
    columns.extend(
        col for col in ["demand", "gen_solar", "gen_wind_onshore", "gen_wind_offshore"] if col in raw_df.columns
    )

    return (
        raw_df
        .select(columns)
        .with_columns(pl.col(col).cast(pl.Float64, strict=False) for col in columns if col != "ds")
        .sort("ds")
        .unique(subset=["ds"], keep="first", maintain_order=True)
        .drop_nulls(subset=["price"])
        .fill_null(strategy="forward")
        .fill_null(strategy="backward")
    )


def fit_and_predict_model(
    model_key: str,
    train_df: pl.DataFrame,
    actual_df: pl.DataFrame,
    horizon: int,
) -> ForecastRun:
    """Fit one configured model and return its forecast plus timing metadata."""
    normalized_key = model_key.lower()
    if normalized_key == "perfect":
        model: IForecaster | PerfectForecast = PerfectForecast()
        model.fit(train_df)
        model.set_actuals(actual_df)
    else:
        model = make_model(normalized_key, horizon)

    fit_start = perf_counter()
    if normalized_key.startswith("xgboost"):
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(train_df)
    elif normalized_key != "perfect":
        model.fit(train_df)
    fit_time_s = perf_counter() - fit_start

    predict_start = perf_counter()
    result = model.predict(horizon=horizon)
    predict_time_s = perf_counter() - predict_start

    return ForecastRun(
        model_key=normalized_key,
        model_name=model.model_name,
        result=result,
        fit_time_s=fit_time_s,
        predict_time_s=predict_time_s,
    )


_XGB_LAGS = [*range(1, 25), 48, 72, 96, 120, 144, 168, 192]
_XGB_BASE_PARAMS = {
    "n_estimators": 50,
    "max_depth": 3,
    "learning_rate": 0.05,
    "min_child_weight": 5,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
}


def _make_xgboost(
    horizon: int,
    xgb_params: dict | None = None,
    tail_weight_alpha: float = 0.0,
    name: str | None = None,
) -> MLForecastXGBoost:
    return MLForecastXGBoost(
        quantity_name="price",
        max_horizon=horizon,
        freq="1h",
        lags=_XGB_LAGS,
        rolling_windows=[24, 168],
        xgb_params={**_XGB_BASE_PARAMS, **(xgb_params or {})},
        tail_weight_alpha=tail_weight_alpha,
        model_name_override=name,
    )


def make_model(model_key: str, horizon: int) -> IForecaster:
    factories: dict[str, Callable[[], IForecaster]] = {
        "seasonal_naive": lambda: SeasonalNaive(quantity_name="price", seasonal_period=24, freq="1h"),
        "mstl": make_mstl,
        "sarimax": make_sarimax,
        "xgboost": lambda: _make_xgboost(horizon, name="XGB-mse"),
        "xgboost_quantile": lambda: _make_xgboost(
            horizon,
            xgb_params={"objective": "reg:quantileerror", "quantile_alpha": 0.80},
            name="XGB-quantile(q=0.80)",
        ),
        "xgboost_tailweight": lambda: _make_xgboost(
            horizon,
            tail_weight_alpha=3.0,
            name="XGB-tailweight(a=3)",
        ),
        "xgboost_combined": lambda: _make_xgboost(
            horizon,
            xgb_params={"objective": "reg:quantileerror", "quantile_alpha": 0.80},
            tail_weight_alpha=3.0,
            name="XGB-combined(q=0.80,tw=3)",
        ),
        "xgboost_multi_quantile": lambda: MLForecastXGBoostMultiQuantile(
            quantity_name="price",
            quantiles=(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
            max_horizon=horizon,
            freq="1h",
            lags=_XGB_LAGS,
            xgb_params=dict(_XGB_BASE_PARAMS),
            rolling_windows=[24, 168],
        ),
        "xgboost_physics": lambda: MLForecastXGBoostWithPhysics(
            quantity_name="price",
            max_horizon=horizon,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            physical_lags=[24, 168],
            xgb_params=dict(_XGB_BASE_PARAMS),
            model_name_override="XGB-physics",
        ),
        "xgboost_residload": lambda: MLForecastXGBoostWithResidualLoad(
            quantity_name="price",
            max_horizon=horizon,
            freq="1h",
            lags=_XGB_LAGS,
            rolling_windows=[24, 168],
            resid_lags=[24, 168],
            xgb_params=dict(_XGB_BASE_PARAMS),
            model_name_override="XGB-residload",
        ),
    }

    if model_key not in factories:
        raise ValueError(f"Unknown model key: {model_key}")
    return factories[model_key]()


def make_mstl() -> IForecaster:
    return MSTLForecaster(
        quantity_name="price",
        season_lengths=[24, 168],
        freq="1h",
        trend_forecaster=Naive(),
    )


def make_sarimax() -> IForecaster:
    return SARIMAXForecaster(
        quantity_name="price",
        covariate_names=[],
        seasonal_period=24,
        order=(1, 0, 1),
        seasonal_order=(0, 0, 0),
        freq="1h",
    )
