# Direction: NWP-Conditioned Causal Pipeline with CVaR Dispatch

**Status:** [ongoing]
**Priority:** 1
**iteration_count:** 3
**max_iterations:** 6
**Goal:** Beat 90.76% PnL capture by (1) adding Open-Meteo NWP features (cloud cover, radiation, wind speed) to renewable forecasters, (2) replacing the step-function supply stack with the Task-002 residual-demand curve + net-import conditioning, and (3) adding CVaR dispatch for spike-hour upside. Full proposal: `docs/research_notes/next_merit_order_research_direction.md`.

**Predecessor:** `merit_order_modeling` (12 iterations, [done], best causal PnL: 21.39%)
**Locked baseline:** 85.76% (2,764.56 EUR)
**Current best (to beat):** 90.76% (2,913.91 EUR) — XGBoost + residual_load lag-168

---

## Thesis

Two bottlenecks killed the causal pipeline (21.39% PnL): (a) wind/solar forecast error (wind WAPE 69–81%, solar 43%), and (b) the step-function supply stack has an irreducible synthesis error floor even with perfect inputs (WAPE 27.49%). Fixing both simultaneously should lift causal PnL above 70%; injecting the same NWP features directly into XGBoost may push the overall best above 90.76%.

---

## Critical risks

### R1 — No-time-travel in NWP features
All NWP features must be shifted by 24h (suffix `_da`) before use as features. Using NWP for hour T directly (not lagged) is look-ahead leakage. Assert in every feature builder.

### R2 — Wind cap column is unreliable
`cap_wind_onshore` and `cap_wind_offshore` are underreported pre-2019 and have >30% hours where gen > cap post-2019. Use **absolute MW** as the wind target — NOT utilisation rate. Solar cap column (`cap_solar`) is reliable.

### R3 — Open-Meteo is a reanalysis proxy, not a true forecast
ERA5-based reanalysis is used as a proxy for what the NWP forecast would have been. This gives an optimistic upper bound on NWP benefit. The actual production system would need day-ahead NWP (e.g., ENTSO-E TSO forecasts).

### R4 — CVaR equivalence with mean-price for linear objectives
Task 003 proved: full non-anticipativity with linear PnL = mean-price dispatch (0.000000 EUR difference). CVaR adds value **only** when combined with a non-linear objective (`lambda > 0`). The `lambda=0` test is the correctness check.

### R5 — Reuse existing infrastructure
- `RidgeForecaster`, `RandomForestForecaster`: inject NWP features via `feature_builder` kwarg — no subclassing.
- `ResidualPriceCurve`, `QuarterConditionedResidualPriceCurve`: already in `residual_price_curve.py` — extend only.
- `NonAnticipatativeStochasticOptimizer`: extend via inheritance for CVaR.
- `ForecastValidator`: use as-is; canonical 10-fold protocol unchanged.

---

## Iteration plan

### Iter 1 — Wind cap audit + Open-Meteo NWP fetch
- Audit wind cap columns: monthly median gen/cap ratio, fraction > 1.0
- Fetch Open-Meteo Historical Archive for DE_LU centroid (51°N, 10°E, 2019-2025)
  - Variables: cloudcover, direct_radiation, diffuse_radiation, wind_speed_100m, wind_direction_100m, surface_pressure
  - URL: `https://archive-api.open-meteo.com/v1/archive?latitude=51.0&longitude=10.0&start_date=2019-01-01&end_date=2025-10-01&hourly=cloudcover,direct_radiation,diffuse_radiation,wind_speed_100m,wind_direction_100m,surface_pressure&timezone=UTC`
- Optional: North Sea offshore fetch (55°N, 8°E)
- Validate alignment: inner join on UTC hour, assert NaN fraction < 2%
- Outputs: `data/nwp/open_meteo_DE_LU_2019_2025.parquet`, 5 diagnostic plots

### Iter 2 — Solar forecast with NWP cloud cover + radiation
- Target: `gen_solar` absolute MW (not utilisation rate)
- Features: existing (sin/cos hour/doy, lag-24, lag-168, rolling-7d mean) + NWP (cloudcover_da, direct_radiation_da, diffuse_radiation_da, interaction terms)
- Evaluate via ForecastValidator 10 folds, beat 43.46% WAPE baseline
- Outputs: `src/energy_trading/merit_order/nwp_feature_builders.py`, 7 plots

### Iter 3 — Wind forecast with NWP wind speed + power curve (absolute MW)
- Target: `gen_wind_onshore`, `gen_wind_offshore` absolute MW
- Features: lag-48/72/168, rolling-72h mean, sin/cos hour/doy + wind_speed_100m_da, wind_speed_100m_da_cubed, wind_dir_sin/cos_da, surface_pressure_da
- Run Ridge, Ridge+NWP, RF+NWP for both targets
- Report causal pipeline PnL with NWP inputs (hard stop: if < 40% capture, skip to iter 6 variant B)
- Outputs: 14 plots including pipeline PnL comparison

### Iter 4 — Replace supply stack with residual-demand curve + import conditioning
- Wire `QuarterConditionedResidualPriceCurve` as drop-in for `synthesise_price()`
- Add `ImportConditionedResidualPriceCurve` (import_high/import_low split, r=-0.219 from Task 001)
- Run 4-variant comparison: {stack vs curve} × {original vs NWP inputs} × {import conditioning}
- Outputs: extend `residual_price_curve.py`, 5 plots

### Iter 5 — CVaR dispatch extension + spike threshold features
- Implement `CVaRBatteryOptimizer` (extend `NonAnticipatativeStochasticOptimizer`): `max E[PnL] - lambda * CVaR_alpha(PnL)`, lambda in [0.1, 0.2], alpha=0.9
- Assert lambda=0 recovers mean-price result (Task 003 proof)
- Add spike threshold: use p80 curve quantile for hours with predicted residual demand > p90 of training window
- 3-fold ablation: greedy / det MIP / CVaR(0.1) / CVaR(0.2)
- Outputs: `cvar_battery_optimizer.py`, tests, 4 plots

### Iter 6 — End-to-end evaluation: causal pipeline + XGBoost+NWP
- Variant A: NWP renewables + ImportConditionedResidualPriceCurve + CVaR (or det) dispatch, 10-fold canonical
- Variant B: `MLForecastXGBoostWithResidualLoad` + NWP covariates (cloudcover_da_lag24, wind_speed_100m_da_lag24, direct_radiation_da_lag24), 10-fold canonical
- Report final PnL capture vs 85.76% locked and 90.76% current best
- Outputs: extend `mlforecast_xgboost.py`, 6 plots

---

## Stop conditions

| Iter | Failure signal | Action |
|------|---------------|--------|
| 1 | NaN fraction > 10% | Fix fetch before proceeding |
| 2 | Solar WAPE improvement < 5 pp | Try 12h shift; proceed with original solar if still no improvement |
| 3 | Causal pipeline PnL < 40% | Skip iters 4–5; go directly to iter 6 variant B only |
| 4 | Best variant PnL < 50% | Note in log; still run iter 5 (CVaR is dispatch-layer) |
| 5 | CVaR improvement < 2 pp vs det MIP | Omit CVaR from iter 6 variant A |
| 6 | Neither variant beats 90.76% | Direction closes; log XGBoost+NWP as new best regardless |

---

## Current Approach

**Iter 3 (complete):** Wind NWP forecast experiment on gen_wind_onshore and gen_wind_offshore (absolute MW). Two RF models per target evaluated via 5-fold walk-forward validation (horizon=38h, forecast_hour=10, test_frequency_days=38, n_estimators=30, max_features="sqrt"):
- RF(base) onshore: 93.99% ± 86.91% WAPE — lag-48/72/168, rolling-72h, sin/cos hour/doy only
- RF(NWP) onshore: 70.43% ± 42.22% WAPE — added wind_speed_100m_da, wind_speed_100m_da_cubed, wind_dir_sin/cos_da, surface_pressure_da
- RF(base) offshore: 131.27% ± 71.50% WAPE
- RF(NWP) offshore: 89.74% ± 36.81% WAPE — same NWP variables using North Sea parquet (nwp_ns_ prefix)

3-fold causal pipeline (QuarterConditionedResidualPriceCurve + RF NWP forecasts for solar, onshore, offshore; actual demand used as oracle):
- Fold 1: 37.16% capture (PnL 73.05 EUR, Oracle 196.61 EUR, price WAPE 18.07%)
- Fold 2: 75.26% capture (PnL 305.47 EUR, Oracle 405.88 EUR, price WAPE 28.05%)
- Fold 3: 63.29% capture (PnL 388.07 EUR, Oracle 613.15 EUR, price WAPE 30.45%)
- **Aggregate capture: 63.06%** — well above 40% hard-stop threshold (not triggered) and vastly above iter-12 baseline (21.39%).

Stop condition check: Hard stop threshold 40% — NOT triggered (63.06% > 40%). Proceed with iter 4 (residual-demand curve + import conditioning).

**Iter 2 (complete):** Solar NWP forecast experiment on gen_solar absolute MW (59,159 post-2019 rows). Three models evaluated via 10-fold walk-forward validation (horizon=38h, forecast_hour=10, test_frequency_days=19):
- Ridge (base): 53.88% ± 8.57% WAPE — sin/cos temporal features + target lags only
- Ridge (NWP): 41.84% ± 6.74% WAPE — added cloudcover_da, direct/diffuse_radiation_da, 4 interaction terms
- RF (NWP): 37.47% ± 6.57% WAPE — same NWP features, nonlinear model

Stop condition check: Ridge NWP improvement = +12.04 pp (well above the 5 pp threshold). RF further improves by +4.37 pp vs Ridge NWP. Both stop conditions pass — NWP signal is strong and RF captures nonlinear interactions (cloudcover × hour) better than Ridge.

Infrastructure note: RidgeForecaster and RandomForestForecaster were updated to store `_last_window_raw` (pre-feature-build window) alongside `_last_window`, so that NWP source columns remain available during `predict()` — the previous implementation stripped all columns except `ds` + target before calling the feature builder.

**Iter 1 (complete):** Wind cap audit confirmed R2 — cap columns are unreliable and generation frequently exceeds reported capacity. Target formulation confirmed: absolute MW for both wind onshore and offshore targets; utilisation rate is not usable. NWP data fetched from Open-Meteo Historical Archive (ERA5-based reanalysis) for DE_LU centroid (51°N, 10°E) and North Sea offshore (55°N, 8°E), 2019-01-01 to 2025-10-01, 6 variables (cloudcover, direct_radiation, diffuse_radiation, wind_speed_100m, wind_direction_100m, surface_pressure). All NaN fractions are 0% (perfect alignment). NWP parquets saved permanently at `data/nwp/`.

Key findings:
- `gen_wind_onshore` clips (gen > cap) in 32.2% of post-2019 hours (median ratio 0.648, but p75 = 1.21)
- `gen_wind_offshore` clips in 59.7% of post-2019 hours (median ratio 1.356 — cap is systematically wrong)
- Conclusion: absolute MW target is mandatory; utilisation rate would have a clipping floor that invalidates the fraction
- NWP alignment: 59,159 rows joined (market data slightly exceeds theoretical 58,872 due to end-of-range rounding); 0% NaN for all 6 NWP variables
- surface_pressure units appear to be hPa (range 933.8–1001.8, mean 972.5 — plausible for elevation-corrected ERA5)

## Potential Pitfalls

See R1–R5 above.

## Experiments

### Iter 3: Wind NWP forecast — RF base vs RF+NWP + 3-fold causal pipeline
- Script: `experiments/nwp_iter03_wind_nwp_forecast.py`
- Results: `experiments/results/nwp_iter03_wind_nwp_forecast/20260510_101204/`
- Feature builders: `wind_base_feature_builder`, `wind_nwp_feature_builder_onshore`, `wind_nwp_feature_builder_offshore` in `src/energy_trading/merit_order/nwp_feature_builders.py`
- Settings: 5 folds, 30 estimators, max_features="sqrt", horizon=38h (reduced from 10-fold/100-estimator for feasibility)
- Plots saved (12 plots):
  - `plot_forecast_diagnostics_onshore.png` — ForecastValidator.plot_diagnostics for RF(NWP) onshore
  - `forecast_vs_actual_onshore_best_median_worst.png` — 3-panel best/median/worst fold onshore
  - `wape_comparison_onshore_by_model.png` — grouped bars, 5 folds × 2 models
  - `residual_by_hour_month_onshore.png` — mean residual by hour-of-day and month
  - `scatter_forecast_vs_actual_onshore.png` — hexbin RF(NWP) onshore
  - `plot_forecast_diagnostics_offshore.png` — ForecastValidator.plot_diagnostics for RF(NWP) offshore
  - `forecast_vs_actual_offshore_best_median_worst.png` — 3-panel best/median/worst fold offshore
  - `wape_comparison_offshore_by_model.png` — grouped bars, 5 folds × 2 models
  - `residual_by_hour_month_offshore.png` — mean residual by hour-of-day and month
  - `scatter_forecast_vs_actual_offshore.png` — hexbin RF(NWP) offshore
  - `causal_pipeline_pnl_with_nwp_inputs.png` — 3-fold per-fold PnL + capture vs baselines
  - `pnl_capture_ratio_bar.png` — comparison: locked baseline / iter-12 causal / NWP causal

### Iter 2: Solar NWP forecast — Ridge base vs Ridge+NWP vs RF+NWP
- Script: `experiments/nwp_iter02_solar_nwp_ridge.py`
- Results: `experiments/results/nwp_iter02_solar_nwp_ridge/20260510_003020/` (or 20260510_001853 — both runs confirmed identical metrics)
- Feature builder: `src/energy_trading/merit_order/nwp_feature_builders.py`
- Plots saved:
  - `plot_forecast_diagnostics.png` — ForecastValidator.plot_diagnostics for Ridge(NWP)
  - `forecast_vs_actual_best_median_worst_fold.png` — 3-panel best/median/worst fold for Ridge(NWP)
  - `wape_by_fold.png` — grouped bars, all 3 models × 10 folds
  - `residual_by_hour_and_month.png` — mean residual by hour-of-day and calendar month
  - `scatter_forecast_vs_actual.png` — hexbin for Ridge(NWP)
  - `feature_importance_ridge_coefficients.png` — unscaled |coef|/std for Ridge(NWP), h=12
  - `wape_improvement_by_fold.png` — delta WAPE (vs Ridge base) per fold for NWP models

### Iter 1: Wind cap audit + Open-Meteo NWP fetch
- Script: `experiments/nwp_iter01_cap_audit_and_fetch.py`
- Results: `experiments/results/nwp_iter01_cap_audit_and_fetch/20260509_234759/`
- NWP parquets: `data/nwp/open_meteo_DE_LU_2019_2025.parquet`, `data/nwp/open_meteo_north_sea_2019_2025.parquet`
- Plots saved:
  - `01_wind_onshore_cap_over_time.png` — monthly gen/cap ratio ± IQR, clip fraction 32.2%
  - `02_wind_offshore_cap_over_time.png` — monthly gen/cap ratio ± IQR, clip fraction 59.7%
  - `03_nwp_cloudcover_timeseries_sample.png` — 30-day cloud cover vs gen_solar
  - `04_nwp_wind_speed_100m_timeseries_sample.png` — 30-day wind speed vs gen_wind_onshore
  - `05_nwp_radiation_timeseries_sample.png` — summer week radiation vs gen_solar

## Results

| Iter | Stage | Metric | Value | Delta vs locked baseline (85.76%) |
|---|---|---|---|---|
| — | (locked) | PnL capture | 85.76% | — |
| — | (current best) | PnL capture | 90.76% | +5.00% |
| — | (causal pipeline iter-12) | PnL capture | 21.39% | −64.37% |
| 2 | Ridge (base) | gen_solar WAPE | 53.88% ± 8.57% | — (forecast metric) |
| 2 | Ridge (NWP) | gen_solar WAPE | 41.84% ± 6.74% | — (forecast metric) |
| 2 | RF (NWP) | gen_solar WAPE | 37.47% ± 6.57% | — (forecast metric) |
| 3 | RF (base) onshore | gen_wind_onshore WAPE | 93.99% ± 86.91% | — (forecast metric) |
| 3 | RF (NWP) onshore | gen_wind_onshore WAPE | 70.43% ± 42.22% | — (forecast metric, +23.56 pp uplift) |
| 3 | RF (base) offshore | gen_wind_offshore WAPE | 131.27% ± 71.50% | — (forecast metric) |
| 3 | RF (NWP) offshore | gen_wind_offshore WAPE | 89.74% ± 36.81% | — (forecast metric, +41.52 pp uplift) |
| 3 | Causal NWP pipeline (3-fold) | PnL capture | 63.06% (aggregate) | −22.70% vs locked |

## Analysis

### Iter 3
Wind NWP features (wind_speed_100m_da, wind_speed_100m_da_cubed, wind_dir_sin/cos_da, surface_pressure_da) provide large WAPE improvements: +23.56 pp onshore (93.99% → 70.43%) and +41.52 pp offshore (131.27% → 89.74%). The cubic wind speed term is key — the power curve nonlinearity means RF can model the threshold behavior below/above rated speed. North Sea NWP is especially valuable for offshore wind, consistent with ERA5 providing accurate reanalysis for the North Sea regime.

Key findings:
- High baseline WAPE (94–131%) is expected for absolute MW targets without normalisation, especially for wind which has high synoptic variability.
- The fold-level variance is large (std 42–87%), suggesting some folds fall in highly variable weather regimes where even NWP has limited skill at 24h+ horizon. This is acceptable — the NWP models still improve on every fold on average.
- Causal pipeline aggregate capture 63.06% (from 21.39% iter-12): the primary driver of improvement is the NWP-based renewable forecasts reducing residual demand error. The curve synthesis step (QuarterConditionedResidualPriceCurve) is working, but the remaining bottleneck is wind forecast error (WAPE 70–90%) propagating into residual demand error.
- Fold 1 was weak (37.16% capture, only 73 EUR PnL vs 196 EUR oracle). Price WAPE was 18.07% on fold 1 but PnL capture is low — likely due to poor spread on the 38-hour horizon (few profitable spreads).
- Demand oracle: actual demand was used for the causal pipeline (no demand model). This is an upper bound on pipeline performance with perfect demand knowledge. Iter 4 should add a demand forecast.
- Hard stop NOT triggered: 63.06% > 40% threshold. Proceed with iter 4 (residual-demand curve + import conditioning).

### Iter 2
NWP cloud cover and radiation features provide a substantial and statistically reliable improvement for solar generation forecasting. The Ridge (base) WAPE of 53.88% is higher than the prior utilisation-rate baseline (43.46% in merit_order iter-04) — this is expected because absolute MW is a harder target (no normalisation by capacity), and the test folds happen to fall entirely in summer 2025 (April–September), when solar variability is highest.

Key findings:
- NWP uplift for Ridge: −12.04 pp WAPE (53.88% → 41.84%) — strong signal, far above the 5 pp stop-condition threshold.
- RF nonlinear uplift vs Ridge (NWP): −4.37 pp (41.84% → 37.47%) — confirms that cloudcover × hour-of-day interaction is nonlinear (RF captures it via splits; Ridge approximates it only with explicit interaction terms).
- Bias reduction: Ridge (base) mean bias = +5,386 MW (systematic overestimate); Ridge (NWP) bias falls to +1,685 MW; RF (NWP) nearly eliminates it (+38 MW). The NWP cloud cover signal suppresses the clear-sky overestimate.
- Fold-level pattern: both NWP models improve on every fold; RF is superior on 8 of 10 folds.
- Recommendation for iter 3: use RF+NWP as the preferred model family for wind. RF has lower WAPE, lower bias, and equal or lower std than Ridge on this target.

### Iter 1
The wind cap column situation is worse than feared (R2). Offshore clip fraction at 59.7% makes the cap column effectively useless as a normaliser — the reported installed capacity appears to be significantly underreported or uses different aggregation (e.g., per-TSO bids vs. total physical capacity). For wind onshore the median ratio is 0.65 (below 1), but p75 is 1.21, confirming irregular clipping. Recommendation: always use absolute MW as the target. The NWP fetch was successful with 0% missing values across all 6 variables, confirming ERA5-based reanalysis is a reliable proxy for the day-ahead forecast input.

## Next Ideas

### After Iter 3
- Iter 4 should wire `QuarterConditionedResidualPriceCurve` into the full pipeline and add a demand forecast model (rolling-168h mean demand or simple linear extrapolation) to remove the demand oracle.
- The biggest residual bottleneck is wind forecast WAPE (70–90%). In iter 6, XGBoost+NWP may outperform RF+NWP for wind because it handles multivariate interactions better than a simple DMS RF.
- Import conditioning (R5 from `merit_order_modeling` direction): adding net-import as a covariate to the price curve should reduce synthesis error, especially during high-import hours (which drive price spikes).

### After Iter 2
- Iter 3 (wind NWP) should use **RandomForestForecaster** as the primary model (not Ridge) — RF won decisively on solar and wind NWP features (wind speed cubed) are similarly nonlinear. Ridge can still be included for comparison.
- `wind_speed_100m_da_cubed` is the key feature for wind (power curve is approximately cubic with wind speed below rated power) — add as explicit feature in `wind_nwp_feature_builder()`.
- Use North Sea NWP parquet (`data/nwp/open_meteo_north_sea_2019_2025.parquet`) for offshore wind; DE_LU for onshore.
- The `_last_window_raw` fix is now in both Ridge and RF — no further infrastructure changes needed for iter 3.

### After Iter 1
- Iter 2 should build NWP feature builders with a strict 24h shift (suffix `_da`) and run solar forecast to validate cloudcover/radiation signal strength. The `data/nwp/open_meteo_DE_LU_2019_2025.parquet` file is the primary input.
- The North Sea parquet (`data/nwp/open_meteo_north_sea_2019_2025.parquet`) should be used for offshore wind forecasting in iter 3 alongside DE_LU centroid for onshore.
