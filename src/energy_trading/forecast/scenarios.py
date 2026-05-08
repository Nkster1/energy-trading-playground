"""Scenario generation utilities for stochastic battery optimization."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, ClassVar

import numpy as np
import polars as pl

from energy_trading.forecast.models.base import ForecastResult
from energy_trading.types import OptimizationInput, PriceTrajectory


@dataclass(frozen=True)
class ScenarioGenerationConfig:
    """Configuration for scenario generation from a probabilistic calibration set."""

    n_scenarios: int = 100
    random_seed: int | None = 42
    center_residuals: bool = False
    condition_by: tuple[str, ...] = ()
    condition_values: dict[str, Any] = field(default_factory=dict)
    match_model_name: bool = True
    fallback_to_unconditioned: bool = True


class ScenarioGenerator(ABC):
    """Base interface for converting forecast distributions into optimization inputs."""

    @abstractmethod
    def fit(self, calibration_df: pl.DataFrame) -> None:
        """Fit the generator on calibration output such as rolling-origin residuals."""

    @abstractmethod
    def generate(self, forecast: ForecastResult, config: ScenarioGenerationConfig) -> OptimizationInput:
        """Generate one or more price trajectories for optimization."""


class ResidualBlockBootstrapScenarioGenerator(ScenarioGenerator):
    """Sample whole residual paths and add them to the current point forecast."""

    _required_columns: ClassVar[set[str]] = {
        "origin_ds",
        "horizon",
        "residual",
        "model_name",
    }

    def __init__(self) -> None:
        self._calibration_df: pl.DataFrame | None = None

    def fit(self, calibration_df: pl.DataFrame) -> None:
        missing = self._required_columns - set(calibration_df.columns)
        if missing:
            raise ValueError(f"calibration_df is missing required columns: {sorted(missing)}")
        if calibration_df.is_empty():
            raise ValueError("calibration_df must contain at least one residual row")

        self._calibration_df = calibration_df.sort(["origin_ds", "horizon"])

    def generate(self, forecast: ForecastResult, config: ScenarioGenerationConfig) -> OptimizationInput:
        if self._calibration_df is None:
            raise ValueError("Call fit() before generate()")
        if config.n_scenarios <= 0:
            raise ValueError("n_scenarios must be positive")

        horizon = len(forecast.forecast_df)
        residual_matrix = self._build_residual_matrix(forecast, config, horizon)
        if config.center_residuals:
            residual_matrix = residual_matrix - residual_matrix.mean(axis=0, keepdims=True)

        rng = np.random.default_rng(config.random_seed)
        sampled_indices = rng.choice(residual_matrix.shape[0], size=config.n_scenarios, replace=True)
        sampled_residuals = residual_matrix[sampled_indices, :]

        ds = forecast.forecast_df["ds"].cast(pl.Datetime).to_numpy().astype("datetime64[ns]")
        point_forecast = forecast.forecast_df[forecast.quantity_name].to_numpy().astype(np.float64)

        trajectories = [
            PriceTrajectory(ds=ds, prices=(point_forecast + residual_path).astype(np.float64), freq=forecast.freq)
            for residual_path in sampled_residuals
        ]
        return OptimizationInput(trajectories=trajectories, quantity_name=forecast.quantity_name)

    def _build_residual_matrix(
        self,
        forecast: ForecastResult,
        config: ScenarioGenerationConfig,
        horizon: int,
    ) -> np.ndarray:
        candidate_df = self._filtered_calibration_df(forecast, config)
        residual_matrix = _complete_residual_paths(candidate_df, horizon)

        if residual_matrix.size > 0:
            return residual_matrix

        if not config.fallback_to_unconditioned:
            raise ValueError("No complete residual paths match the scenario-generation filters")

        fallback_df = self._calibration_df
        if fallback_df is None:
            raise ValueError("Call fit() before generate()")
        if config.match_model_name and "model_name" in fallback_df.columns:
            model_df = fallback_df.filter(pl.col("model_name") == forecast.model_name)
            if not model_df.is_empty():
                fallback_df = model_df

        residual_matrix = _complete_residual_paths(fallback_df, horizon)
        if residual_matrix.size == 0:
            raise ValueError(f"No complete residual paths with horizon {horizon} are available")
        return residual_matrix

    def _filtered_calibration_df(self, forecast: ForecastResult, config: ScenarioGenerationConfig) -> pl.DataFrame:
        if self._calibration_df is None:
            raise ValueError("Call fit() before generate()")

        df = self._calibration_df
        if config.match_model_name and "model_name" in df.columns:
            df = df.filter(pl.col("model_name") == forecast.model_name)

        condition_values = _condition_values_from_forecast(forecast) | config.condition_values
        for column in config.condition_by:
            if column not in df.columns or column not in condition_values:
                continue
            df = df.filter(pl.col(column) == condition_values[column])

        return df


def _complete_residual_paths(calibration_df: pl.DataFrame, horizon: int) -> np.ndarray:
    if calibration_df.is_empty():
        return np.empty((0, horizon), dtype=np.float64)

    residual_paths = []
    for _, group_df in calibration_df.group_by("origin_ds", maintain_order=True):
        horizon_df = group_df.filter(pl.col("horizon") <= horizon).sort("horizon")
        if len(horizon_df) != horizon:
            continue
        if horizon_df["horizon"].to_list() != list(range(1, horizon + 1)):
            continue
        residual_paths.append(horizon_df["residual"].to_numpy().astype(np.float64))

    if not residual_paths:
        return np.empty((0, horizon), dtype=np.float64)
    return np.vstack(residual_paths)


class QuantileInterpolatedScenarioGenerator(ScenarioGenerator):
    """Sample scenarios by applying inverse-CDF interpolation to quantile forecasts.

    Each forecast must carry quantile columns ``{quantity_name}_qNN``.

    **Independent uniforms** (``use_empirical_copula=False``): draws
    ``u_{s,h} ~ U(0,1)`` independently for every scenario *s* and horizon *h*, then
    inverts the per-timestamp quantile curve.  This is a useful diagnostic because
    it reveals the marginal distribution shape, but it destroys daily-path structure.

    **Empirical copula** (``use_empirical_copula=True``): instead of independent
    uniforms, it samples whole historical rank vectors from the calibration residuals
    (``u_{j,1..H}``), so cross-hour dependence comes from observed error patterns.
    The marginal distributions still come from the current quantile forecast.
    """

    def __init__(self, *, use_empirical_copula: bool = False) -> None:
        self.use_empirical_copula = use_empirical_copula
        self._calibration_df: pl.DataFrame | None = None

    def fit(self, calibration_df: pl.DataFrame) -> None:
        """Store calibration residuals used to build rank vectors (copula mode only)."""
        self._calibration_df = calibration_df.sort(["origin_ds", "horizon"]) if not calibration_df.is_empty() else calibration_df

    def generate(self, forecast: ForecastResult, config: ScenarioGenerationConfig) -> OptimizationInput:
        quantiles, q_matrix = _extract_quantile_matrix(forecast)
        if quantiles is None or q_matrix is None:
            raise ValueError(
                f"ForecastResult has no quantile columns for '{forecast.quantity_name}'. "
                "Train the model with quantile objectives and check column naming."
            )

        horizon = q_matrix.shape[1]
        rng = np.random.default_rng(config.random_seed)

        if self.use_empirical_copula:
            uniform_matrix = self._sample_empirical_rank_vectors(forecast, config, horizon, rng)
        else:
            # Independent uniforms — marginal-only diagnostic
            uniform_matrix = rng.uniform(0.0, 1.0, size=(config.n_scenarios, horizon))

        # Invert quantile curve per timestamp: shape (n_scenarios, horizon)
        prices_matrix = _invert_quantile_curve(quantiles, q_matrix, uniform_matrix)

        ds = forecast.forecast_df["ds"].cast(pl.Datetime).to_numpy().astype("datetime64[ns]")
        trajectories = [
            PriceTrajectory(ds=ds, prices=prices_matrix[s].astype(np.float64), freq=forecast.freq)
            for s in range(config.n_scenarios)
        ]
        return OptimizationInput(trajectories=trajectories, quantity_name=forecast.quantity_name)

    def _sample_empirical_rank_vectors(
        self,
        forecast: ForecastResult,
        config: ScenarioGenerationConfig,
        horizon: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample whole historical rank-vector paths from calibration residuals."""
        if self._calibration_df is None or self._calibration_df.is_empty():
            # Fall back to independent uniforms when no calibration data available
            return rng.uniform(0.0, 1.0, size=(config.n_scenarios, horizon))

        cal = self._calibration_df
        if config.match_model_name and "model_name" in cal.columns:
            model_cal = cal.filter(pl.col("model_name") == forecast.model_name)
            if not model_cal.is_empty():
                cal = model_cal

        rank_matrix = _build_rank_matrix(cal, horizon)
        if rank_matrix.shape[0] == 0:
            return rng.uniform(0.0, 1.0, size=(config.n_scenarios, horizon))

        idx = rng.choice(rank_matrix.shape[0], size=config.n_scenarios, replace=True)
        return rank_matrix[idx]


def _extract_quantile_matrix(forecast: ForecastResult) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract sorted quantile levels and matrix from ForecastResult.

    Returns (quantiles_1d, q_matrix) where q_matrix has shape (n_quantiles, horizon).
    Returns (None, None) if no quantile columns found.
    """
    df = forecast.forecast_df
    prefix = f"{forecast.quantity_name}_q"
    quantile_cols = [c for c in df.columns if c.startswith(prefix)]
    if not quantile_cols:
        return None, None

    # Parse numeric quantile levels from column names (e.g. price_q05 → 0.05)
    parsed: list[tuple[float, str]] = []
    for col in quantile_cols:
        suffix = col[len(prefix):]
        try:
            parsed.append((int(suffix) / 100.0, col))
        except ValueError:
            continue

    if not parsed:
        return None, None

    parsed.sort(key=lambda x: x[0])
    quantile_levels = np.array([p[0] for p in parsed])
    col_names = [p[1] for p in parsed]
    q_matrix = np.vstack([df[c].to_numpy().astype(np.float64) for c in col_names])  # (n_q, horizon)
    return quantile_levels, q_matrix


def _invert_quantile_curve(
    quantiles: np.ndarray,
    q_matrix: np.ndarray,
    uniform_matrix: np.ndarray,
) -> np.ndarray:
    """Invert per-timestamp quantile curves for a batch of uniform samples.

    Args:
        quantiles: shape (n_q,) — quantile levels in ascending order.
        q_matrix: shape (n_q, horizon) — quantile values per timestamp.
        uniform_matrix: shape (n_scenarios, horizon) — uniform samples in [0,1].

    Returns:
        prices_matrix: shape (n_scenarios, horizon)
    """
    n_scenarios, horizon = uniform_matrix.shape
    prices_matrix = np.empty((n_scenarios, horizon), dtype=np.float64)
    for h in range(horizon):
        prices_matrix[:, h] = np.interp(uniform_matrix[:, h], quantiles, q_matrix[:, h])
    return prices_matrix


def _build_rank_matrix(calibration_df: pl.DataFrame, horizon: int) -> np.ndarray:
    """Build empirical rank vectors from calibration residuals.

    For each origin in the calibration data, compute PIT-like ranks by
    normalising the residual path to [0, 1] via its empirical rank among all
    calibration residuals for that horizon.

    Returns array of shape (n_complete_origins, horizon).
    """
    if calibration_df.is_empty():
        return np.empty((0, horizon), dtype=np.float64)

    # Compute per-horizon empirical rank for each residual
    cal = calibration_df.filter(pl.col("horizon") <= horizon).sort(["horizon", "residual"])
    if cal.is_empty():
        return np.empty((0, horizon), dtype=np.float64)

    # Rank within each horizon group, normalised to (0, 1)
    cal = cal.with_columns(
        (pl.col("residual").rank("ordinal").over("horizon") / (pl.col("residual").count().over("horizon") + 1)).alias("u")
    )

    rank_paths = []
    for _, group_df in cal.group_by("origin_ds", maintain_order=True):
        h_df = group_df.sort("horizon").filter(pl.col("horizon") <= horizon)
        if len(h_df) != horizon:
            continue
        if h_df["horizon"].to_list() != list(range(1, horizon + 1)):
            continue
        rank_paths.append(h_df["u"].to_numpy().astype(np.float64))

    if not rank_paths:
        return np.empty((0, horizon), dtype=np.float64)
    return np.vstack(rank_paths)


def _condition_values_from_forecast(forecast: ForecastResult) -> dict[str, Any]:
    first_target = forecast.forecast_df["ds"].cast(pl.Datetime)[0]
    first_target_dt = _to_python_datetime(first_target)
    origin_dt = first_target_dt - _freq_to_timedelta(forecast.freq)
    return {
        "origin_hour": origin_dt.hour,
        "origin_dow": origin_dt.weekday(),
        "target_hour": first_target_dt.hour,
        "target_dow": first_target_dt.weekday(),
        "month": first_target_dt.month,
    }


def _freq_to_timedelta(freq: str) -> timedelta:
    freq_to_delta: dict[str, timedelta] = {
        "1h": timedelta(hours=1),
        "h": timedelta(hours=1),
        "hours": timedelta(hours=1),
        "1d": timedelta(days=1),
        "d": timedelta(days=1),
        "days": timedelta(days=1),
    }
    try:
        return freq_to_delta[freq]
    except KeyError as exc:
        raise ValueError(f"Unsupported freq '{freq}'. Supported: {list(freq_to_delta)}") from exc


def _to_python_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    if isinstance(value, np.datetime64):
        return datetime.utcfromtimestamp(value.astype("datetime64[ns]").astype(np.int64) / 1_000_000_000)
    raise TypeError(f"Expected datetime-like value, got {type(value)!r}")
