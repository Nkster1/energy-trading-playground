# Weather / NWP Feature Plan for Renewable Forecasting

**Date:** 2026-05-10
**Status:** Design — no code written yet
**Baseline context:**
- Locked PnL capture baseline: 85.76%
- Current best: 90.76% (XGBoost + residual_load lag-168)
- Solar (gen_solar / cap_solar utilisation): 43.46% WAPE — limited by cloud-cover variability unexplained by lag features
- Wind onshore (utilisation): ~69% WAPE — additionally inflated by bad capacity columns; absolute-MW target likely better
- Wind offshore: similar issues to onshore; better capacity factors expected to make NWP more impactful
- Causal pipeline bottleneck: WAPE rises from 26% → 38% when using forecast vs actual residual demand

No NWP features exist anywhere in the codebase. ERA5/Open-Meteo are the entry point.

---

## 1. Key Features per Target

### Solar (gen_solar, 43.46% WAPE)

The current feature set (`hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`, `lag_24`, `lag_168`, `rolling_7d_mean`) captures the deterministic envelope of solar production: the position of the sun in the sky. The residuals are almost entirely explained by cloud cover. NWP features attack this directly.

| Feature | Physical rationale | Priority |
|---|---|---|
| `cloudcover` (0–1 fraction) | Attenuates GHI; single largest unexplained variance source | **1 — critical** |
| `direct_radiation` (W/m²) | Direct beam component; blocked entirely by thick cloud | **2 — high** |
| `diffuse_radiation` (W/m²) | Scattered component; still present under partial cloud | **3 — high** |
| `temperature_2m` (°C) | Panel efficiency drops ~0.4%/°C above 25°C; matters in summer | **4 — medium** |
| Aerosol optical depth | Relevant only for pollution/dust events; marginal gain for DE_LU | **5 — low** |

The lag features already capture day-length seasonality implicitly; the NWP variables add the cloud-variability dimension that lags cannot reconstruct.

**Ridge interaction terms to add explicitly (lag-based model):**
- `cloudcover × hour_sin` — cloud effect differs at sunrise vs midday
- `cloudcover × hour_cos` — symmetric with above
- `direct_radiation × doy_sin` / `direct_radiation × doy_cos` — seasonal zenith angle modulation

**For XGBoost / RF:** pass raw NWP features without manual interactions; the tree structure discovers them.

### Wind Onshore (utilisation_wind_onshore, ~69% WAPE)

**Pre-NWP prerequisite:** the cap column issue must be fixed first. The reported 69% WAPE is inflated by bad or step-changing `cap_wind_onshore` values that make the utilisation ratio unreliable. Switch to forecasting absolute MW (`gen_wind_onshore` in MW) directly, or at minimum audit and smooth the capacity column. This single change may halve WAPE before any NWP is added.

After fixing cap columns:

| Feature | Physical rationale | Priority |
|---|---|---|
| `wind_speed_100m` (m/s) | Hub height for modern onshore turbines (~100m); primary driver | **1 — critical** |
| `wind_speed_100m³` (derived) | Power output scales as v³ below rated wind speed (~13 m/s) | **2 — critical** |
| `wind_direction_100m` (degrees) | Fleet-level alignment and wake effects; convert to sin/cos | **3 — high** |
| `surface_pressure` / MSLP (hPa) | Synoptic-scale pressure gradient drives wind; leading indicator | **4 — high** |
| `temperature_2m` (°C) | Air density ρ ∝ 1/T; power output ∝ ρ × v³; ~2–4% effect | **5 — medium** |

**Wind speed encoding for Ridge:**
Do not use raw `wind_speed_100m` alone. Add `wind_speed_100m_cubed` = `wind_speed_100m ** 3` as an explicit feature. Optionally also add a clipped version above rated speed (e.g., `min(wind_speed_100m, 13.0)`) to capture the flat region of the power curve.

**Wind direction encoding:**
Convert degrees to `wind_dir_sin = sin(2π × degrees / 360)` and `wind_dir_cos = cos(2π × degrees / 360)`. Do not use raw degrees (discontinuity at 360°/0°).

### Wind Offshore (utilisation_wind_offshore, similar to onshore)

| Feature | Physical rationale | Priority |
|---|---|---|
| `wind_speed_100m` (m/s) | Hub height ~120–150m offshore; 100m is close enough for area avg | **1 — critical** |
| `wind_speed_100m³` (derived) | Same cubic relationship | **2 — critical** |
| `wind_direction_100m` (sin/cos) | Open-sea wakes less clustered; still relevant at fleet scale | **3 — high** |
| `surface_pressure` / MSLP | Same synoptic driver | **4 — high** |
| Wave height / sea state | Affects availability (turbines shut down in extreme sea state); optional | **5 — low** |

Offshore has better capacity factors and less curtailment than onshore, so NWP-based wind speed should explain more of the variance. Expect larger WAPE reduction here than onshore.

---

## 2. Data Sources

### Recommended: Open-Meteo Historical Archive (start here)

**Why:** Zero registration, single GET request, free, returns hourly CSV/JSON from ERA5 + CERRA reanalysis for any lat/lon, 1940–present. Directly joinable to the parquet on UTC timestamp.

**API endpoint template:**
```
https://archive-api.open-meteo.com/v1/archive
  ?latitude=51.0
  &longitude=10.0
  &start_date=2019-01-01
  &end_date=2025-10-01
  &hourly=wind_speed_10m,wind_speed_100m,wind_direction_100m,
          direct_radiation,diffuse_radiation,cloudcover,
          surface_pressure,temperature_2m
  &wind_speed_unit=ms
  &timezone=UTC
```

Single-point lat/lon: `51.0°N, 10.0°E` is approximately the geographic centroid of DE_LU. This is adequate for a fleet-level aggregate; area averaging over a grid would be marginally better but requires ERA5 CDS access.

**Expected output:** ~58,000 rows × 8 columns (2019-01-01 to 2025-10-01 at hourly resolution). File size ~5 MB as CSV.

**Fetch script (do not run, specification only):**
```python
import httpx, polars as pl, io

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 51.0,
    "longitude": 10.0,
    "start_date": "2019-01-01",
    "end_date": "2025-10-01",
    "hourly": ",".join([
        "wind_speed_10m",
        "wind_speed_100m",
        "wind_direction_100m",
        "direct_radiation",
        "diffuse_radiation",
        "cloudcover",
        "surface_pressure",
        "temperature_2m",
    ]),
    "wind_speed_unit": "ms",
    "timezone": "UTC",
    "format": "csv",
}
resp = httpx.get(url, params=params, timeout=60.0)
resp.raise_for_status()

# Parse — Open-Meteo CSV has 3 header rows; skip them
df = pl.read_csv(
    io.StringIO(resp.text),
    skip_rows=3,
    new_columns=["ds"] + list(params["hourly"].split(",")),
    try_parse_dates=True,
)
df.write_parquet("data/nwp_open_meteo_DE_LU_2019_2025.parquet")
```

### ERA5 via Copernicus CDS (more complete, grid-area averages)

**When to use:** after the Open-Meteo prototype validates that NWP features actually reduce WAPE. ERA5 allows spatial averaging over a DE_LU bounding box (`lat: 47–55°N, lon: 5–15°E`) which is more representative for fleet-level wind.

- **Registration:** free at cds.climate.copernicus.eu; requires API key in `~/.cdsapirc`
- **Python client:** `cdsapi` (add to requirements.txt)
- **Variables:** `100m_u_component_of_wind`, `100m_v_component_of_wind`, `surface_solar_radiation_downwards`, `total_cloud_cover`, `2m_temperature`, `mean_sea_level_pressure`
- **Latency:** ~5 days behind real-time; suitable for training but not live forecasting
- **Resolution:** 0.25° grid; fetch as area average over DE_LU bounding box

### ENTSO-E Day-Ahead Wind/Solar Forecasts

**When to use:** if the goal is to mimic what a real market participant sees at forecast time (day-ahead, 10:00 UTC).

- **Source:** `entsoe-py` library, `query_wind_and_solar_forecast(country_code="DE_LU", ...)`
- **Advantage:** already day-ahead safe; represents what TSOs publish before gate closure
- **Disadvantage:** the ENTSO-E forecast itself has errors; it is not NWP — it is an aggregated TSO submission
- **Note:** may not be available for all historical years or may have gaps

### DWD ICON Model Forecasts

- **When:** if DE-specific NWP is needed at higher resolution
- **Download:** `wetterdienst` Python library or DWD open-data FTP
- **Complexity:** significantly higher than Open-Meteo; parse GRIB2 files, spatial interpolation
- **Recommend:** do not use until Open-Meteo prototype is validated

---

## 3. Smallest Offline Dataset Worth Adding

**File:** `data/nwp_open_meteo_DE_LU_2019_2025.parquet`

**Contents:**
- Rows: ~57,984 (2019-01-01 00:00 UTC to 2025-10-01 23:00 UTC, hourly)
- Columns: `ds` (UTC datetime), `wind_speed_100m`, `wind_direction_100m`, `direct_radiation`, `diffuse_radiation`, `cloudcover`, `surface_pressure`, `temperature_2m`
- Size: ~5 MB parquet
- Lat/lon: 51.0°N, 10.0°E (DE_LU centroid single point)

**Why this is sufficient to start:** all existing ENTSO-E parquet data is for the DE_LU bidding zone as a single aggregate. A single-point NWP value is commensurate with that; it does not need to be spatially averaged to be useful.

**Join key:** `ds` column in UTC, matching the `timestamp` column in the existing parquet (rename on join).

---

## 4. No-Time-Travel Enforcement

This project enforces strict no-time-travel discipline (see `IForecasterWithCovariates` in `src/energy_trading/forecast/models/base.py`). NWP features are no exception.

### Training phase

The `RidgeForecaster` trains horizon-h models using features computed at the **forecast origin** (time T), targeting y(T+h). For NWP features used in training:

- **Rule:** any NWP feature for target hour T+h must have been **issued at T or earlier**.
- **In historical reanalysis (ERA5/Open-Meteo):** the reanalysis value for hour T is not a forecast; it is a hindcast derived from observations. To simulate what a day-ahead forecast would have been, **shift all NWP features by 24h**: use `nwp_feature.shift(24)` in the feature builder when assigning to target hour T.
- **Concrete implementation in feature builder:**
  ```python
  # NWP features available at T-24h (simulating day-ahead forecast issuance)
  df.with_columns(
      pl.col("nwp_cloudcover").shift(24).alias("nwp_cloudcover_da"),
      pl.col("nwp_wind_speed_100m").shift(24).alias("nwp_wind_speed_100m_da"),
      # ...
  )
  ```

### Evaluation phase

- `ForecastValidator` calls `fit(train_df up to T-1)` then `predict(horizon=38)`.
- NWP covariate DataFrame passed to the forecaster must contain only values from `<= T` (the forecast origin).
- If using `IForecasterWithCovariates`, pass NWP values for hours T+1..T+38 as explicit future covariates — these must represent what was available at T (i.e., the day-ahead NWP forecast issued before T).
- **Red flag test:** if adding NWP improves WAPE by more than ~40 percentage points, suspect leakage. Solar with perfect cloud cover knowledge cannot get below ~5–10% WAPE; if you see 2%, you are leaking future NWP.

### Production use

- In production, use Open-Meteo forecast API (`api.open-meteo.com`, not `archive-api`) or ENTSO-E wind/solar forecasts to get genuinely future-looking NWP values for the next 38 hours.
- The `IForecasterWithCovariates` interface is already designed for this: pass the NWP forecast for hours T+1..T+38 as the covariate DataFrame.

---

## 5. Mandatory Plots for Any NWP Experiment

Do not commit an NWP experiment without producing and saving all of the following:

| Plot | Filename pattern | What it shows |
|---|---|---|
| Ridge coefficient magnitude (NWP vs lag features) | `plot_feature_importance_{target}.png` | Whether NWP features dominate or are swamped by lag features; if coefficients are near-zero, NWP features are not contributing |
| WAPE per fold: baseline vs NWP | `plot_wape_comparison_{target}.png` | Bar chart with two series (before/after NWP), fold-by-fold |
| Scatter: actual vs NWP driver | `plot_scatter_nwp_vs_actual_{target}.png` | `gen_solar` vs `direct_radiation`; `gen_wind_onshore` vs `wind_speed_100m³`; if scatter shows weak correlation, the NWP variable is not useful |
| Residual vs NWP feature | `plot_residual_vs_nwp_{target}.png` | Model residuals (forecast - actual) on y-axis, NWP feature on x-axis; a flat line means the NWP feature is already captured; a slope means it adds information |
| Bias by hour: baseline vs NWP | `plot_bias_by_hour_comparison_{target}.png` | Same as iter 5 bias-by-hour plots but overlaid; NWP should flatten the morning/evening bias humps for solar and the stormy-weather bias for wind |

---

## 6. Feature Interactions for Ridge Forecasters

Ridge is a linear model. NWP features with nonlinear or interactive effects must be hand-engineered before being passed to Ridge. XGBoost/RF discover these automatically.

### Solar — Ridge interaction terms

```python
# Mandatory interactions for solar utilisation Ridge model:
df.with_columns(
    # Cloud effect depends on solar elevation (time of day)
    (pl.col("nwp_cloudcover_da") * pl.col("hour_sin")).alias("cloud_x_hour_sin"),
    (pl.col("nwp_cloudcover_da") * pl.col("hour_cos")).alias("cloud_x_hour_cos"),
    # Radiation modulated by season (zenith angle changes)
    (pl.col("nwp_direct_radiation_da") * pl.col("doy_sin")).alias("direct_rad_x_doy_sin"),
    (pl.col("nwp_direct_radiation_da") * pl.col("doy_cos")).alias("direct_rad_x_doy_cos"),
    # Cloud × season (winter clouds less impactful in absolute MW)
    (pl.col("nwp_cloudcover_da") * pl.col("doy_sin")).alias("cloud_x_doy_sin"),
)
```

### Wind — Ridge interaction terms and power curve

Wind speed has a cubic relationship with power output. For Ridge, make this explicit:

```python
# Mandatory for wind Ridge model:
df.with_columns(
    # Power-curve cubic term
    (pl.col("nwp_wind_speed_100m_da") ** 3).alias("wind_speed_cubed"),
    # Rated-speed clip: flat region above ~13 m/s
    pl.col("nwp_wind_speed_100m_da").clip(upper_bound=13.0).alias("wind_speed_clipped"),
    # Air density correction (proxy): wind × pressure / temperature
    # P_air ∝ pressure / (temperature + 273.15)
    (pl.col("nwp_surface_pressure_da") / (pl.col("nwp_temperature_2m_da") + 273.15)).alias("air_density_proxy"),
    # Wind direction as cyclic pair
    ((2 * np.pi * pl.col("nwp_wind_direction_100m_da") / 360).sin()).alias("wind_dir_sin"),
    ((2 * np.pi * pl.col("nwp_wind_direction_100m_da") / 360).cos()).alias("wind_dir_cos"),
)
```

### For XGBoost / RF

Pass raw NWP values (`wind_speed_100m_da`, `cloudcover_da`, `direct_radiation_da`, etc.) without manual interaction terms. Trees partition the feature space and discover the power curve nonlinearity automatically. The cubic term may still help as an additional feature for faster convergence, but is not required.

---

## 7. Implementation Sequence

This sequence minimises wasted work:

1. **Fix wind cap columns** (no NWP needed): audit `cap_wind_onshore` and `cap_wind_offshore` for step-changes; consider forecasting absolute MW instead of utilisation rate. Run iter 5 again with MW target. Expected: WAPE drops from ~69% to ~40–50%.

2. **Fetch Open-Meteo data**: run the fetch script above for 2019-2025. Store as `data/nwp_open_meteo_DE_LU_2019_2025.parquet`. Time: < 5 minutes.

3. **Solar NWP prototype** (easier target, cleaner signal): write `experiments/merit_order_iter06_solar_nwp_ridge.py`. Add `nwp_cloudcover_da`, `nwp_direct_radiation_da`, `nwp_diffuse_radiation_da` with 24h shift. Run 10-fold validation. Generate mandatory plots. Expected: WAPE drops from 43.46% to ~25–35%.

4. **Wind NWP prototype**: write `experiments/merit_order_iter07_wind_nwp_ridge.py`. Add `nwp_wind_speed_100m_da`, `wind_speed_cubed`, `wind_dir_sin`, `wind_dir_cos` with 24h shift. Run 10-fold. Expected: WAPE drops from ~40–50% (after cap fix) to ~30–40%.

5. **Evaluate impact on causal pipeline PnL**: integrate improved renewable forecasts into the merit-order causal pipeline. Measure PnL capture improvement over 90.76% baseline.

6. **If gain > 1% PnL**: consider ERA5 area-average (spatial average over DE_LU bounding box) to replace single-point Open-Meteo. This adds ~1 day of setup but may reduce forecast error by a further 5–15% WAPE.

---

## 8. Open Questions

- **Cap column diagnosis:** what exactly are the bad cap columns in iter 5? Need to plot `cap_wind_onshore` over time to see if there are implausible step-changes or zeros. This diagnosis should happen before any NWP experiment.
- **ENTSO-E forecast vs ERA5:** ENTSO-E publishes TSO day-ahead wind/solar forecasts. These may outperform a raw NWP feature because they already incorporate the TSO's own forecasting chain. Worth fetching for comparison.
- **Spatial representativeness:** a single point at 51°N, 10°E is the DE_LU centroid. Offshore wind (primarily North Sea and Baltic) is at ~54–56°N, 6–14°E. Consider fetching a second NWP point at ~55°N, 8°E specifically for offshore wind.
- **Forecast issuance time:** the 24h shift assumed here (NWP forecast issued at T-24h used for hour T) is conservative. In practice, ECMWF issues forecasts at 00:00 and 12:00 UTC; the day-ahead market gate closure is around 12:00 UTC D-1. A more realistic shift for the 10:00 UTC forecast origin might be 22–24h.
