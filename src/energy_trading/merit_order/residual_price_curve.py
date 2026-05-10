"""Residual-demand-to-price curve: empirical, binned, and quarter-conditioned variants.

A lightweight alternative to the deterministic supply-stack synthesiser.
Instead of building an explicit supply stack and intersecting with demand,
this module fits a monotone (or approximately monotone) statistical curve
from (residual_demand, price) observations and uses it to predict prices
at inference time.

Residual demand is defined as:
    residual_demand = total_demand - sum(RENEWABLES_UNCENSORED generation)

Higher residual demand means less cheap renewable supply is covering load,
so marginal cost comes from progressively more expensive dispatchable plants.

Classes:
    ResidualPriceCurve          — global binned quantile curve
    QuarterConditionedResidualPriceCurve  — one curve per calendar quarter (Q1-Q4)
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Core binned-quantile curve
# ---------------------------------------------------------------------------

class ResidualPriceCurve:
    """Binned quantile curve mapping residual demand → price.

    Fit by bucketing residual-demand observations into equal-frequency bins
    and computing a quantile (default: median) of price within each bin.
    At predict time, each query is assigned to the nearest bin centroid and
    returns the stored quantile price.

    For out-of-range queries the nearest bin edge is used (clamp).

    Parameters
    ----------
    n_bins:
        Number of equal-frequency bins (default 20).
    quantile:
        Target quantile in (0, 1) to compute per bin (0.5 = median).
    """

    def __init__(self, n_bins: int = 20, quantile: float = 0.5) -> None:
        if not 1 <= n_bins:
            raise ValueError(f"n_bins must be ≥ 1, got {n_bins}")
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"quantile must be in (0, 1), got {quantile}")
        self.n_bins = n_bins
        self.quantile = quantile
        # Set after fit():
        self._bin_centers: NDArray[np.float64] | None = None
        self._bin_prices: NDArray[np.float64] | None = None
        self._train_min: float | None = None
        self._train_max: float | None = None

    # ------------------------------------------------------------------
    def fit(self, residual_demand: NDArray[np.float64], price: NDArray[np.float64]) -> None:
        """Fit the curve from paired (residual_demand, price) arrays.

        Parameters
        ----------
        residual_demand:
            1-D array of residual demand values (MW).
        price:
            1-D array of corresponding prices (EUR/MWh).  Must have the
            same length as *residual_demand*.

        Notes
        -----
        NaN / Inf rows are dropped silently.
        If a bin would contain fewer than 2 observations its quantile is
        estimated from the nearest non-empty bin (forward-fill, then
        backward-fill).
        """
        rd = np.asarray(residual_demand, dtype=float).ravel()
        p = np.asarray(price, dtype=float).ravel()
        if rd.shape != p.shape:
            raise ValueError(f"Shape mismatch: residual_demand {rd.shape} vs price {p.shape}")

        mask = np.isfinite(rd) & np.isfinite(p)
        rd, p = rd[mask], p[mask]
        if len(rd) == 0:
            raise ValueError("No finite (residual_demand, price) pairs after cleaning")

        self._train_min = float(rd.min())
        self._train_max = float(rd.max())

        # Equal-frequency bin edges
        pct_edges = np.linspace(0.0, 100.0, self.n_bins + 1)
        bin_edges = np.percentile(rd, pct_edges)
        # Ensure strict monotonicity (remove duplicate edges)
        bin_edges = np.unique(bin_edges)
        n_actual = len(bin_edges) - 1
        if n_actual < 1:
            # Degenerate: all values identical → single bin
            bin_edges = np.array([rd.min() - 1e-9, rd.max() + 1e-9])
            n_actual = 1

        centers: list[float] = []
        prices: list[float | None] = []

        for i in range(n_actual):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            # Include right edge in last bin, left-open otherwise
            if i == n_actual - 1:
                mask_bin = (rd >= lo) & (rd <= hi)
            else:
                mask_bin = (rd >= lo) & (rd < hi)
            bin_p = p[mask_bin]
            centers.append(float((lo + hi) / 2.0))
            if len(bin_p) >= 1:
                prices.append(float(np.quantile(bin_p, self.quantile)))
            else:
                prices.append(None)

        # Forward-fill then backward-fill missing bin prices
        prices_arr: list[float | None] = list(prices)
        last_valid: float | None = None
        for i, v in enumerate(prices_arr):
            if v is not None:
                last_valid = v
            elif last_valid is not None:
                prices_arr[i] = last_valid
        last_valid = None
        for i in range(len(prices_arr) - 1, -1, -1):
            if prices_arr[i] is not None:
                last_valid = prices_arr[i]
            elif last_valid is not None:
                prices_arr[i] = last_valid

        if any(v is None for v in prices_arr):
            raise RuntimeError("Could not fill all bin prices — check input data")

        self._bin_centers = np.array(centers, dtype=float)
        self._bin_prices = np.array(prices_arr, dtype=float)

    # ------------------------------------------------------------------
    def predict(self, residual_demand: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict price for an array of residual-demand values.

        Each value is matched to the nearest bin centroid (clamped to the
        fitted range).  Output shape equals input shape.

        Parameters
        ----------
        residual_demand:
            Array of any shape.

        Returns
        -------
        np.ndarray of float64, same shape as *residual_demand*.
        """
        if self._bin_centers is None or self._bin_prices is None:
            raise RuntimeError("Call fit() before predict()")

        rd = np.asarray(residual_demand, dtype=float)
        original_shape = rd.shape
        rd_flat = rd.ravel()

        # Warn on out-of-range but don't raise — clamp to nearest bin
        if self._train_min is not None and self._train_max is not None:
            n_below = int(np.sum(rd_flat < self._train_min))
            n_above = int(np.sum(rd_flat > self._train_max))
            if n_below > 0 or n_above > 0:
                warnings.warn(
                    f"ResidualPriceCurve.predict: {n_below} values below training min "
                    f"({self._train_min:.0f}) and {n_above} above training max "
                    f"({self._train_max:.0f}). Clamping to nearest bin.",
                    UserWarning,
                    stacklevel=2,
                )

        # Vectorised nearest-centroid lookup
        idx = np.argmin(np.abs(self._bin_centers[None, :] - rd_flat[:, None]), axis=1)
        result = self._bin_prices[idx]
        return result.reshape(original_shape)

    # ------------------------------------------------------------------
    @property
    def bin_centers(self) -> NDArray[np.float64]:
        """Bin centroids (fitted residual-demand values)."""
        if self._bin_centers is None:
            raise RuntimeError("Call fit() before accessing bin_centers")
        return self._bin_centers.copy()

    @property
    def bin_prices(self) -> NDArray[np.float64]:
        """Predicted price per bin centroid."""
        if self._bin_prices is None:
            raise RuntimeError("Call fit() before accessing bin_prices")
        return self._bin_prices.copy()

    def is_fitted(self) -> bool:
        return self._bin_centers is not None


# ---------------------------------------------------------------------------
# Quarter-conditioned variant
# ---------------------------------------------------------------------------

_QUARTER_LABELS = ("Q1", "Q2", "Q3", "Q4")


def _quarter_of_month(month: int) -> str:
    """Return 'Q1'..'Q4' for a given month (1-12)."""
    return f"Q{(month - 1) // 3 + 1}"


class QuarterConditionedResidualPriceCurve:
    """Four independent ResidualPriceCurves, one per calendar quarter.

    This captures the time-varying merit order (e.g. seasonal fuel-cost
    changes, capacity outage patterns).

    Parameters
    ----------
    n_bins:
        Passed to each child ResidualPriceCurve.
    quantile:
        Passed to each child ResidualPriceCurve.
    fallback:
        Strategy when a quarter has no training data:
        ``"global"`` (default) — fall back to a globally-fitted curve;
        ``"error"`` — raise RuntimeError.
    """

    def __init__(
        self,
        n_bins: int = 20,
        quantile: float = 0.5,
        fallback: Literal["global", "error"] = "global",
    ) -> None:
        self.n_bins = n_bins
        self.quantile = quantile
        self.fallback = fallback
        self._curves: dict[str, ResidualPriceCurve] = {}
        self._global_curve: ResidualPriceCurve | None = None

    # ------------------------------------------------------------------
    def fit(
        self,
        df: pl.DataFrame,
        residual_col: str,
        price_col: str,
        quarter_col: str,
    ) -> None:
        """Fit one curve per quarter found in *df[quarter_col]*.

        Parameters
        ----------
        df:
            Polars DataFrame containing at minimum *residual_col*,
            *price_col*, and *quarter_col*.
        residual_col:
            Column name for residual demand (numeric).
        price_col:
            Column name for price (numeric).
        quarter_col:
            Column name whose values are strings in {'Q1','Q2','Q3','Q4'}.
            Values outside this set are dropped with a warning.
        """
        required = {residual_col, price_col, quarter_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")

        # Fit global fallback curve
        self._global_curve = ResidualPriceCurve(n_bins=self.n_bins, quantile=self.quantile)
        global_rd = df[residual_col].to_numpy().astype(float)
        global_p = df[price_col].to_numpy().astype(float)
        self._global_curve.fit(global_rd, global_p)

        # Fit per-quarter curves
        self._curves = {}
        for q in _QUARTER_LABELS:
            sub = df.filter(pl.col(quarter_col) == q)
            if len(sub) == 0:
                warnings.warn(
                    f"QuarterConditionedResidualPriceCurve: no data for quarter {q}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            rd_q = sub[residual_col].to_numpy().astype(float)
            p_q = sub[price_col].to_numpy().astype(float)
            curve = ResidualPriceCurve(n_bins=self.n_bins, quantile=self.quantile)
            curve.fit(rd_q, p_q)
            self._curves[q] = curve

    # ------------------------------------------------------------------
    def predict(
        self,
        residual_demand: NDArray[np.float64],
        quarter: NDArray[np.str_],
    ) -> NDArray[np.float64]:
        """Predict price given residual-demand and quarter arrays.

        Parameters
        ----------
        residual_demand:
            1-D array of residual-demand values (MW).
        quarter:
            1-D array of quarter labels ('Q1'..'Q4'), same length as
            *residual_demand*.

        Returns
        -------
        1-D np.ndarray of float64.
        """
        if not self._curves and self._global_curve is None:
            raise RuntimeError("Call fit() before predict()")

        rd = np.asarray(residual_demand, dtype=float).ravel()
        q = np.asarray(quarter, dtype=str).ravel()
        if rd.shape != q.shape:
            raise ValueError(f"Shape mismatch: residual_demand {rd.shape} vs quarter {q.shape}")

        result = np.empty(len(rd), dtype=float)

        for label in np.unique(q):
            mask = q == label
            if label in self._curves:
                result[mask] = self._curves[label].predict(rd[mask])
            elif self.fallback == "global" and self._global_curve is not None:
                warnings.warn(
                    f"QuarterConditionedResidualPriceCurve: unknown quarter {label!r}, "
                    "falling back to global curve.",
                    UserWarning,
                    stacklevel=2,
                )
                result[mask] = self._global_curve.predict(rd[mask])
            else:
                raise RuntimeError(
                    f"No curve fitted for quarter {label!r} and fallback='error'"
                )

        return result

    # ------------------------------------------------------------------
    def get_curve(self, quarter: str) -> ResidualPriceCurve:
        """Return the fitted ResidualPriceCurve for a given quarter label."""
        if quarter not in self._curves:
            raise KeyError(f"No curve for quarter {quarter!r}. Fitted quarters: {list(self._curves)}")
        return self._curves[quarter]

    def is_fitted(self) -> bool:
        return bool(self._curves) or self._global_curve is not None


# ---------------------------------------------------------------------------
# Convenience: compute residual demand from a Polars DataFrame
# ---------------------------------------------------------------------------

def compute_residual_demand(
    df: pl.DataFrame,
    demand_col: str = "demand",
    renewable_cols: list[str] | None = None,
) -> pl.Series:
    """Compute residual demand as demand minus sum of renewable generation.

    Parameters
    ----------
    df:
        DataFrame with demand and renewable generation columns.
    demand_col:
        Column name for total demand (MW).
    renewable_cols:
        List of generation column names to subtract.  If None, uses the
        RENEWABLES_UNCENSORED list from plant_taxonomy.
    """
    from energy_trading.merit_order.plant_taxonomy import RENEWABLES_UNCENSORED

    if renewable_cols is None:
        renewable_cols = RENEWABLES_UNCENSORED

    present = [c for c in renewable_cols if c in df.columns]
    missing = [c for c in renewable_cols if c not in df.columns]
    if missing:
        warnings.warn(
            f"compute_residual_demand: columns not found and skipped: {missing}",
            UserWarning,
            stacklevel=2,
        )

    renewable_sum = pl.lit(0.0)
    for col in present:
        renewable_sum = renewable_sum + pl.col(col).fill_null(0.0)

    return df.select((pl.col(demand_col) - renewable_sum).alias("residual_demand"))["residual_demand"]


def add_quarter_column(df: pl.DataFrame, ts_col: str = "timestamp") -> pl.DataFrame:
    """Add a 'quarter' string column ('Q1'..'Q4') derived from a datetime column."""
    return df.with_columns(
        pl.concat_str(
            [
                pl.lit("Q"),
                ((pl.col(ts_col).dt.month() - 1) // 3 + 1).cast(pl.Utf8),
            ]
        ).alias("quarter")
    )
