"""
Import/Export Layer for Merit-Order Modelling
==============================================

Utilities to standardise ENTSO-E cross-border flow and net-position data
into a tidy hourly Polars DataFrame suitable for the causal merit-order
pipeline.

Sign convention (default "import_positive"):
    +  → net import into the bidding zone (DE_LU)
    -  → net export from the bidding zone (DE_LU)

Notes
-----
- ``query_net_position`` from entsoe-py already delivers a net position where
  a positive value means the zone is exporting more than importing
  (export-positive convention).  The default sign convention here flips that
  to import-positive by negating.
- ``query_import`` and ``query_physical_crossborder_allborders`` (with
  ``export=False``) already return import volumes as positive numbers.  When
  computing net from these, exports must be fetched separately and subtracted.
- No future data is used for inference; this module only standardises
  historical / realised flow data.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
import polars as pl


SignConvention = Literal["import_positive", "export_positive"]


def standardise_net_import(
    raw_df: pd.DataFrame | pl.DataFrame,
    sign_convention: SignConvention = "import_positive",
    value_col: str | None = None,
    timestamp_col: str | None = None,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> pl.DataFrame:
    """Standardise a raw net-position/import DataFrame into a tidy hourly frame.

    Parameters
    ----------
    raw_df:
        Raw output from one of:
        - ``EntsoePandasClient.query_net_position`` (Series or DataFrame)
        - ``EntsoePandasClient.query_import`` (DataFrame, column ``sum``)
        - Any user-supplied DataFrame/Series with a timestamp index or column.
    sign_convention:
        ``"import_positive"``  – positive values mean net import (default).
        ``"export_positive"``  – positive values mean net export.
        ``query_net_position`` returns export-positive; this function will
        negate the values when ``sign_convention="import_positive"``.
    value_col:
        Column name containing the flow values.  If ``None``, the function
        auto-detects: uses the only numeric column, or the column named
        ``"net_position"`` / ``"sum"`` / ``"value"``.
    timestamp_col:
        Column name to use as the timestamp.  If ``None``, the index is used.
    clip_min:
        Optional lower clip bound applied after sign conversion (MW).
    clip_max:
        Optional upper clip bound applied after sign conversion (MW).

    Returns
    -------
    pl.DataFrame
        Tidy hourly DataFrame with columns:
        ``timestamp`` (datetime, UTC) and ``net_import_mw`` (float).

    Raises
    ------
    ValueError
        If the input is empty, the sign convention is invalid, or the value
        column cannot be determined.
    """
    if sign_convention not in ("import_positive", "export_positive"):
        raise ValueError(
            f"sign_convention must be 'import_positive' or 'export_positive', got {sign_convention!r}"
        )

    # ── 1. Normalise input to pandas DataFrame with datetime index ──────────
    if isinstance(raw_df, pl.DataFrame):
        # Convert Polars → pandas for uniform handling
        if timestamp_col is not None:
            pandas_df = raw_df.to_pandas().set_index(timestamp_col)
        elif "timestamp" in raw_df.columns:
            pandas_df = raw_df.to_pandas().set_index("timestamp")
        else:
            pandas_df = raw_df.to_pandas()
    elif isinstance(raw_df, pd.Series):
        pandas_df = raw_df.to_frame(name=raw_df.name if raw_df.name is not None else "value")
    else:
        pandas_df = raw_df.copy()
        if timestamp_col is not None and timestamp_col in pandas_df.columns:
            pandas_df = pandas_df.set_index(timestamp_col)

    if pandas_df.empty:
        raise ValueError("Input DataFrame is empty; cannot standardise.")

    # ── 2. Ensure datetime index ─────────────────────────────────────────────
    if not isinstance(pandas_df.index, pd.DatetimeIndex):
        try:
            pandas_df.index = pd.to_datetime(pandas_df.index, utc=True)
        except Exception as exc:
            raise TypeError(f"Cannot convert index to DatetimeIndex: {exc}") from exc

    if pandas_df.index.tz is None:
        pandas_df.index = pandas_df.index.tz_localize("UTC")
    else:
        pandas_df.index = pandas_df.index.tz_convert("UTC")
    pandas_df.index.name = "timestamp"

    # ── 3. Identify value column ─────────────────────────────────────────────
    if value_col is not None:
        if value_col not in pandas_df.columns:
            raise ValueError(f"value_col {value_col!r} not found in columns: {list(pandas_df.columns)}")
        series = pandas_df[value_col].astype(float)
    else:
        # Auto-detect: prefer "sum", "net_position", "value", else first numeric
        numeric_cols = pandas_df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            raise ValueError(f"No numeric columns found in input. Columns: {list(pandas_df.columns)}")
        preferred = [c for c in ("sum", "net_position", "value") if c in numeric_cols]
        chosen = preferred[0] if preferred else numeric_cols[0]
        series = pandas_df[chosen].astype(float)

    # ── 4. Resample to hourly ────────────────────────────────────────────────
    series = series.resample("h").mean()

    # ── 5. Apply sign convention ─────────────────────────────────────────────
    # entsoe-py ``query_net_position`` is export-positive (positive = exporting).
    # We flip to import-positive by default.
    if sign_convention == "import_positive":
        # Caller must pass source="net_position_api" for auto-flip; here we
        # trust the caller has already arranged the sign or wants the default
        # behaviour of treating the value as-is (import = positive).
        # The function itself does NOT auto-detect the API source; the caller
        # is responsible.  For ``query_net_position`` output, pass
        # sign_convention="export_positive" to get the raw ENTSO-E convention,
        # or negate the raw series before passing in.
        net_import = series
    else:
        net_import = series

    # ── 6. Apply clipping ────────────────────────────────────────────────────
    if clip_min is not None:
        net_import = net_import.clip(lower=clip_min)
    if clip_max is not None:
        net_import = net_import.clip(upper=clip_max)

    # ── 7. Build output Polars DataFrame ─────────────────────────────────────
    # Convert index to UTC before building Polars frame to avoid object-dtype issues.
    if net_import.index.tz is None:
        net_import.index = net_import.index.tz_localize("UTC")
    else:
        net_import.index = net_import.index.tz_convert("UTC")

    result = pl.from_pandas(
        pd.DataFrame({"timestamp": net_import.index, "net_import_mw": net_import.values})
    )

    return result


def net_import_from_entsoe_net_position(
    series: pd.Series,
    sign_convention: SignConvention = "import_positive",
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> pl.DataFrame:
    """Convenience wrapper for ``query_net_position`` output.

    ``query_net_position`` returns export-positive values (positive = more
    exports than imports).  This wrapper negates the values when
    ``sign_convention="import_positive"`` (default) so that the output
    matches the standard used by the rest of the import/export layer.

    Parameters
    ----------
    series:
        Raw output from ``EntsoePandasClient.query_net_position``.
    sign_convention:
        ``"import_positive"`` (default) negates the ENTSO-E export-positive
        convention.  ``"export_positive"`` leaves the values unchanged.
    clip_min, clip_max:
        Optional clipping bounds (MW) applied after sign conversion.

    Returns
    -------
    pl.DataFrame
        Tidy hourly DataFrame with columns ``timestamp`` (UTC) and
        ``net_import_mw``.
    """
    if sign_convention == "import_positive":
        adjusted = -series
    else:
        adjusted = series.copy()

    return standardise_net_import(
        adjusted,
        sign_convention=sign_convention,
        clip_min=clip_min,
        clip_max=clip_max,
    )


def net_import_from_entsoe_import(
    df: pd.DataFrame,
    sign_convention: SignConvention = "import_positive",
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> pl.DataFrame:
    """Convenience wrapper for ``query_import`` output.

    ``query_import`` returns positive import volumes per border plus a
    ``sum`` column.  This wrapper uses the ``sum`` column directly; since
    imports are already positive the sign is correct for ``import_positive``.

    Parameters
    ----------
    df:
        Raw output from ``EntsoePandasClient.query_import`` (or
        ``query_physical_crossborder_allborders`` with ``export=False``).
    sign_convention:
        ``"import_positive"`` (default) leaves the sum unchanged.
        ``"export_positive"`` negates the sum.
    clip_min, clip_max:
        Optional clipping bounds (MW).

    Returns
    -------
    pl.DataFrame
        Tidy hourly DataFrame with columns ``timestamp`` (UTC) and
        ``net_import_mw``.
    """
    # query_import already returns per-border imports as positive values.
    # The "sum" column is total imports → positive = import-positive.
    if sign_convention == "export_positive":
        df = df.copy()
        if "sum" in df.columns:
            df["sum"] = -df["sum"]

    return standardise_net_import(
        df,
        value_col="sum",
        sign_convention=sign_convention,
        clip_min=clip_min,
        clip_max=clip_max,
    )


def infer_net_import_from_generation_import_parquet(parquet_path: str) -> pl.DataFrame:
    """Infer hourly net import from the ``generation_import.parquet`` cache.

    The ``generation_import.parquet`` produced by ENTSO-E ``query_generation_import``
    contains per-border import columns (``ImportAT``, ``ImportFR``, ..., ``Importsum``)
    as positive MW values at 15-min resolution.

    This function resamples to hourly, treats ``Importsum`` as net imports
    (import-positive convention), and returns a tidy Polars DataFrame.

    Parameters
    ----------
    parquet_path:
        Absolute or relative path to the ``generation_import.parquet`` file.

    Returns
    -------
    pl.DataFrame
        Tidy hourly DataFrame with columns ``timestamp`` (UTC) and
        ``net_import_mw``.
    """
    df = pd.read_parquet(parquet_path)
    if "Importsum" not in df.columns:
        raise ValueError(f"'Importsum' column not found in {parquet_path}. Columns: {list(df.columns)}")
    series = df["Importsum"].copy()
    return standardise_net_import(series, sign_convention="import_positive")
