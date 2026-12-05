# Next Research Direction: NWP-Conditioned Causal Pipeline with CVaR Dispatch

**Proposed direction name:** `nwp_causal_pipeline`
**Predecessor:** `merit_order_modeling` (12 iterations, [done])
**Proposed max_iterations:** 6
**Target baseline to beat:** 90.76% PnL capture (2,913.91 EUR)
**Locked baseline:** 85.76% PnL capture (2,764.56 EUR)

---

## 1. Thesis

The completed `merit_order_modeling` direction established that the deterministic causal pipeline
achieves only 21.39% PnL capture — a 69-point gap below the current best (90.76%) — because
two independent error sources compound: (a) wind and solar forecast error dominates component
WAPE (wind_onshore 58.93%, wind_offshore 81.31%), and (b) the step-function supply stack has an
irreducible synthesis error floor even under perfect inputs (WAPE 27.49%). The new direction's
hypothesis is that replacing the two bottlenecks simultaneously will close most of the gap: adding
Open-Meteo NWP features (cloud cover, direct radiation, 100m wind speed) to the renewable
forecasters will halve component WAPE toward the 25–35% solar and 30–40% wind ranges demonstrated
in similar European markets; replacing the step-function supply stack with the `QuarterConditionedResidualPriceCurve`
(Task 002, WAPE 26.0% on actual inputs) will cut synthesis error by roughly 28 WAPE points;
and augmenting the price-synthesis residual with net-import conditioning (Task 001, r = −0.219)
plus a CVaR dispatch extension (Task 003/005 design) will capture shortage-spike upside that the
deterministic pipeline systematically misses. Together these changes should lift causal-pipeline
PnL capture from 21.39% to above 70% and, if the NWP renewable forecasts also help the direct
XGBoost baseline (which already sits at 90.76%), the same NWP features can be injected as
covariates into `MLForecastXGBoostWithResidualLoad` in Iteration 6 to push the overall best
above 90.76%.

---

## 2. Success Metric

**Primary metric:** PnL capture ratio vs locked baseline (85.76%), using the canonical protocol:
- `ForecastValidator`, 10 folds, `forecast_hour=10`, `test_frequency_days=19`
- `forecast_horizon=38h`, greedy PnL (or MIP PnL for CVaR iteration), `n_estimators=300`
- `SimpleBatterySimulator.simulated_trading_pnl()` is the sole evaluator

**Secondary metrics:**
- Solar utilisation WAPE: beat the iter-04 Ridge baseline of 43.46% (target: < 35%)
- Wind onshore absolute MW WAPE: beat the iter-09 pipeline's 58.93% (target: < 40%)
- Wind offshore absolute MW WAPE: beat iter-09's 81.31% (target: < 50%)
- End-to-end price WAPE: beat iter-09 causal pipeline 54.18% (target: < 35%)

**Hard stopping criterion:** if Iteration 3 (wind NWP evaluation) shows PnL capture below 40%
for the NWP-upgraded causal pipeline (vs 21.39% iter-09 baseline), the wind WAPE improvement
is insufficient to change the pipeline bottleneck ranking — pivot to injecting NWP features
directly into the XGBoost direct-price model instead of continuing the causal pipeline rebuild.

---

## 3. Locked Baseline

- **Locked baseline:** 85.76% PnL capture (2,764.56 EUR)
  `XGBoost + rolling features`, canonical 10-fold protocol, `n=300`
- **Current best:** 90.76% PnL capture (2,913.91 EUR)
  `MLForecastXGBoostWithResidualLoad` (residual_load lag-168 covariate), same protocol
- **Perfect PnL upper bound:** 100% capture (3,210.39 EUR)
- **Target for this direction:** beat 90.76% (2,913.91 EUR)

All PnL deltas reported against the locked baseline (85.76%). The current best is the practical
comparison target but deltas must be reported against 85.76% per process invariant.

---

## 4. Six-Iteration Plan

### Iteration 1 — Wind cap column audit + Open-Meteo NWP fetch (DE_LU, 2019–2025)

**Goal:** establish a clean wind target (absolute MW, not utilisation rate) and fetch all NWP
data needed for iterations 2 and 3.

**Justification for merging cap-audit and fetch:** Task 006 confirmed that the cap column issue
is the prerequisite gate before NWP can be meaningfully tested for wind. The Open-Meteo fetch
is a single API call (~30 lines) with no modelling risk. Merging them fills one iteration without
overloading it and ensures iteration 2 can immediately test both fixes.

**Tasks:**
1. Audit `cap_wind_onshore` and `cap_wind_offshore` columns: plot monthly median gen/cap ratio,
   identify clip-to-1 fraction, decide on target formulation (absolute MW confirmed as better
   than utilisation rate per RESEARCH_LOG iter-05).
2. Fetch Open-Meteo Historical Archive for DE_LU centroid (51°N, 10°E, 2019-01-01 to 2025-10-01):
   variables `cloudcover`, `direct_radiation`, `diffuse_radiation`, `wind_speed_100m`,
   `wind_direction_100m`, `surface_pressure`. Save as `data/nwp/open_meteo_DE_LU_2019_2025.parquet`.
3. Optional second fetch for North Sea offshore centroid (55°N, 8°E) for wind_offshore NWP.
4. Validate alignment: merge NWP parquet with market data parquet on UTC hour; confirm row count
   and NaN fraction per column.

**Output contract:**
- `data/nwp/open_meteo_DE_LU_2019_2025.parquet` (primary NWP store)
- `data/nwp/open_meteo_north_sea_2019_2025.parquet` (optional, offshore)
- `experiments/nwp_iter01_cap_audit_and_fetch.py` (audit script)
- `experiments/results/nwp_iter01_cap_audit_and_fetch/<timestamp>/` with:
  - `cap_audit_summary.csv` (monthly gen/cap stats)
  - `nwp_alignment_summary.csv` (NaN fractions, row counts)
  - `01_wind_onshore_cap_over_time.png`
  - `02_wind_offshore_cap_over_time.png`
  - `03_nwp_cloudcover_timeseries_sample.png`
  - `04_nwp_wind_speed_100m_timeseries_sample.png`
  - `05_nwp_radiation_timeseries_sample.png`

**Dependency:** none (first iteration)

**No new source files required.** The fetch is a pure data engineering script.

---

### Iteration 2 — Solar forecast with NWP cloud cover and radiation features

**Goal:** replace the iter-04 Ridge solar utilisation forecast (WAPE 43.46%) with an
NWP-conditioned Ridge that targets solar absolute MW (avoiding cap-column issues) and achieves
< 35% WAPE.

**Tasks:**
1. Extend `RidgeForecaster` with a solar-NWP feature builder:
   - Keep existing features: `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`, `lag_24`, `lag_168`, `rolling_7d_mean`
   - Add NWP features (24h-shifted to enforce no-time-travel):
     `cloudcover_da`, `direct_radiation_da`, `diffuse_radiation_da`
   - Add interaction terms: `cloudcover_da × hour_sin`, `cloudcover_da × hour_cos`,
     `direct_radiation_da × doy_sin`, `direct_radiation_da × doy_cos`
   - Target: `gen_solar` (absolute MW, not utilisation rate; avoids cap_solar drift)
2. Run 10-fold walk-forward validation (38h horizon, `forecast_hour=10`) and compare WAPE to
   iter-04 baseline (43.46%). Report per-fold WAPE with and without NWP features.
3. Verify no-time-travel: assert all NWP columns have suffix `_da` and are shifted by 24h.

**Output contract:**
- `src/energy_trading/merit_order/nwp_feature_builders.py` (new, solar NWP feature builder function)
- `experiments/nwp_iter02_solar_nwp_ridge.py`
- `experiments/results/nwp_iter02_solar_nwp_ridge/<timestamp>/` with all 5 mandatory forecast plots:
  1. `plot_forecast_diagnostics.png` (ForecastValidator.plot_diagnostics())
  2. `forecast_vs_actual_best_median_worst_fold.png`
  3. `wape_by_fold.png`
  4. `residual_by_hour_and_month.png`
  5. `scatter_forecast_vs_actual.png`
  6. `feature_importance_ridge_coefficients.png`
  7. `wape_improvement_ridge_vs_nwp_ridge_by_fold.png`

**Dependency:** Iteration 1 (NWP parquet must exist and be aligned)

**Stopping signal:** if NWP reduces solar WAPE by < 5 pp (i.e. stays above 38%), check whether
the 24h shift is too conservative (try 12h shift as sensitivity) or whether the NWP point is
unrepresentative. If still no improvement after sensitivity, log failure and proceed to iteration 3
with the original solar model.

---

### Iteration 3 — Wind forecast with NWP wind speed and power curve (absolute MW target)

**Goal:** replace the iter-05 wind forecast (WAPE 69% onshore, inflated by cap column issue)
with an NWP-conditioned forecast using absolute MW as the target and power-curve non-linearity.

**Tasks:**
1. Implement wind NWP feature builder for `RidgeForecaster` (onshore) and `RandomForestForecaster` (onshore RF sensitivity):
   - Base features: `lag_48`, `lag_72`, `lag_168`, `rolling_72h_mean`, `hour_sin`, `hour_cos`,
     `doy_sin`, `doy_cos`
   - NWP features (24h-shifted): `wind_speed_100m_da`, `wind_speed_100m_da_cubed`,
     `wind_dir_sin_da`, `wind_dir_cos_da`, `surface_pressure_da`
   - Target: `gen_wind_onshore` and `gen_wind_offshore` (absolute MW, NOT utilisation rate)
2. Run 10-fold validation for both onshore and offshore with Ridge (baseline), Ridge+NWP, and RF+NWP.
   Report WAPE by model and fold. Identify synoptic-event spike folds (those above 100% WAPE).
3. For offshore: use North Sea NWP point if fetched in iter 1; fall back to DE_LU centroid with note.
4. Report full causal pipeline PnL using the NWP-improved wind/solar forecasts + iter-09 supply
   stack synthesis (to isolate the contribution of better input forecasts before touching the
   synthesis layer in iter 4).

**Output contract:**
- Add wind NWP feature builder to `src/energy_trading/merit_order/nwp_feature_builders.py`
- `experiments/nwp_iter03_wind_nwp_forecast.py`
- `experiments/results/nwp_iter03_wind_nwp_forecast/<timestamp>/` with:
  1. All 5 mandatory forecast plots for each of onshore and offshore (10 plots total)
  2. `wape_comparison_onshore_by_model.png` (Ridge / Ridge+NWP / RF+NWP side-by-side per fold)
  3. `wape_comparison_offshore_by_model.png`
  4. `causal_pipeline_pnl_with_nwp_inputs.png` (vs iter-09 deterministic_primary baseline)
  5. `pnl_capture_ratio_bar.png`

**Dependency:** Iteration 1 (NWP data), Iteration 2 (solar NWP model available for joint use)

**Hard stop trigger:** if causal pipeline PnL capture with NWP inputs remains < 40% (vs 21.39%
iter-09 without NWP), the wind/solar forecast error is not the primary bottleneck; pivot to
injecting NWP features directly into `MLForecastXGBoostWithResidualLoad` (skip iterations 4–5,
go straight to iteration 6 on the direct model). This corresponds to the "< 80% of 90.76%" clause
in the stopping criterion section (hard stop at 40% captures the causal direction; the XGBoost
pivot is separately evaluated in iteration 6).

---

### Iteration 4 — Replace supply stack with residual-demand curve + net import conditioning

**Goal:** replace the iter-08/09 step-function supply stack with `QuarterConditionedResidualPriceCurve`
(Task 002, WAPE 26.0% on actual inputs) and add net-import as a conditioning signal (Task 001).

**Tasks:**
1. Wire `QuarterConditionedResidualPriceCurve` into the end-to-end pipeline as a drop-in
   replacement for `synthesise_price()`. The curve is already implemented in
   `src/energy_trading/merit_order/residual_price_curve.py`.
2. Add net-import as a second conditioning axis: split the residual-demand curve into two halves
   by net-import regime (low import: import < median, high import: import >= median) and fit
   separate binned curves. Use `Importsum` from the cached parquet as the proxy (Task 001 confirmed
   r = −0.219 with the merit-order residual); True net position requires live API — use parquet
   proxy for historical backtest.
3. Run 10-fold evaluation using NWP-improved renewable inputs (from iters 2–3) and the new curve
   synthesis. Compare: (a) iter-09 stack + original inputs, (b) residual curve + original inputs,
   (c) residual curve + NWP inputs, (d) residual curve + NWP inputs + import conditioning.

**Output contract:**
- No new source files; extend `residual_price_curve.py` with an `ImportConditionedResidualPriceCurve`
  class (import_high / import_low split, same interface as `QuarterConditionedResidualPriceCurve`)
- `experiments/nwp_iter04_residual_curve_integration.py`
- `experiments/results/nwp_iter04_residual_curve_integration/<timestamp>/` with:
  1. `wape_comparison_synthesis_variants.png` (4 variants, 10 folds each)
  2. `price_synthesis_residual_by_import_regime.png` (import_high vs import_low price curve)
  3. `pnl_capture_by_variant_bar.png`
  4. `forecast_price_vs_actual_best_median_worst_fold.png` (for variant (d))
  5. `cumulative_pnl_by_variant.png`

**Dependency:** Iterations 2–3 (NWP forecasts), no new data fetch required

**Stopping signal:** if variant (d) achieves < 50% PnL capture, the causal pipeline is still
too error-prone to be a standalone trading model; note this in the log and proceed to iter 5
for CVaR (which may recover some spike value) and iter 6 for the XGBoost injection.

---

### Iteration 5 — CVaR dispatch extension + spike threshold features

**Goal:** add a CVaR objective term to the dispatch optimizer and evaluate whether it captures
spike-hour upside that the deterministic pipeline misses. Use the spike design from Task 005.

**Tasks:**
1. Implement `CVaRBatteryOptimizer` extending `NonAnticipatativeStochasticOptimizer` (which is
   already in `src/energy_trading/optimization/nonanticipative_stochastic_optimizer.py`):
   - Add auxiliary variables `eta` (VaR) and `z_s` (excess loss per scenario)
   - Objective: `max E[PnL] - lambda * CVaR_alpha(PnL)`, lambda in [0.1, 0.2], alpha=0.9
   - Linear reformulation (textbook; ~50 new lines). Bound `eta` to [-500, 1000] EUR/MWh.
   - Test: `lambda=0` recovers the mean-price deterministic result (proven in Task 003)
2. Add spike threshold features to the residual-demand curve: flag hours where predicted
   residual demand > p90 of training window; use p80 curve quantile for those hours (per
   Task 002 tail-error finding: p80 reduces tail MAE by ~30 EUR/MWh vs p50).
3. Run 3-fold ablation (high-volatility folds only) comparing: greedy, deterministic MIP,
   CVaR MIP (lambda=0.1), CVaR MIP (lambda=0.2). Measure PnL and CVaR cost separately.
   Use the NWP + residual curve pipeline from iters 3–4 as the scenario input.

**Output contract:**
- `src/energy_trading/optimization/cvar_battery_optimizer.py` (new, ~150 lines)
- `tests/test_cvar_battery_optimizer.py` (new, minimum 10 tests: lambda=0 recovery, CVaR
  monotonicity in lambda, shape checks, physical constraints preserved)
- `experiments/nwp_iter05_cvar_dispatch.py`
- `experiments/results/nwp_iter05_cvar_dispatch/<timestamp>/` with:
  1. `dispatch_comparison_greedy_vs_mip_vs_cvar.png`
  2. `pnl_by_strategy_and_lambda.png`
  3. `cvar_cost_vs_pnl_tradeoff.png` (Pareto-style, lambda as parameter)
  4. `charge_discharge_soc_overlay_best_fold.png`

**Dependency:** Iterations 3–4 (NWP + residual curve pipeline needed as scenario input)

**Stopping signal:** if CVaR MIP (lambda=0.2) does not improve PnL over deterministic MIP by
at least 2% PnL capture on the 3-fold test, spike scenarios are not covering tail hours well
enough for CVaR to add value; proceed to iter 6 without CVaR in the final pipeline.

---

### Iteration 6 — End-to-end evaluation: NWP-conditioned causal pipeline + XGBoost injection

**Goal:** produce a final apples-to-apples comparison against the locked baseline (85.76%) and
current best (90.76%) using the canonical 10-fold protocol. Test two final variants: (A) the
full NWP-conditioned causal pipeline with residual curve + import conditioning + CVaR dispatch
(if iter 5 CVaR was positive), and (B) inject NWP features as direct covariates into
`MLForecastXGBoostWithResidualLoad` and evaluate whether the same NWP data that helped the
causal model also helps the state-of-the-art direct model.

**Tasks:**
1. Assemble variant A: NWP renewable forecasts (iters 2–3) + `ImportConditionedResidualPriceCurve`
   (iter 4) + CVaR or deterministic dispatch (iter 5). Run full 10-fold canonical protocol.
2. Assemble variant B: extend `MLForecastXGBoostWithResidualLoad` with NWP covariates
   (`cloudcover_da_lag24`, `wind_speed_100m_da_lag24`, `direct_radiation_da_lag24`). Run full
   10-fold canonical protocol. Compare to the 90.76% existing best.
3. Report final PnL capture ratios for both variants vs locked baseline. Declare success if
   either variant exceeds 90.76%.

**Output contract:**
- Extend `src/energy_trading/forecast/models/ml/mlforecast_xgboost.py` with NWP covariate
  option (new `MLForecastXGBoostWithNWP` subclass or constructor parameter)
- `experiments/nwp_iter06_final_evaluation.py`
- `experiments/results/nwp_iter06_final_evaluation/<timestamp>/` with:
  1. All 3 mandatory PnL plots: `forecast_price_vs_actual_by_fold.png`,
     `charge_discharge_overlay.png`, `cumulative_pnl_all_variants.png`
  2. `pnl_capture_ratio_summary_bar.png` (all variants + baselines on one chart)
  3. `wape_by_fold_final_variants.png`
  4. `feature_importance_xgboost_with_nwp.png` (for variant B)

**Dependency:** All previous iterations

**Direction close condition:** after iter 6, regardless of outcome, close this direction and
log the final result. If variant B beats 90.76%, it becomes the new current best row in
`autoresearch.md`. If neither variant beats 90.76%, the locked baseline remains.

---

## 5. Required Code Modules

### New files

| File | Purpose | Iteration |
|------|---------|-----------|
| `data/nwp/open_meteo_DE_LU_2019_2025.parquet` | Fetched NWP data store | 1 |
| `data/nwp/open_meteo_north_sea_2019_2025.parquet` | Optional offshore NWP point | 1 |
| `src/energy_trading/merit_order/nwp_feature_builders.py` | Solar and wind NWP feature builder functions (no new abstraction layer; functions injected as `feature_builder` kwargs to existing `RidgeForecaster` and `RandomForestForecaster`) | 2 |
| `src/energy_trading/optimization/cvar_battery_optimizer.py` | CVaR extension to `NonAnticipatativeStochasticOptimizer` | 5 |
| `tests/test_cvar_battery_optimizer.py` | Unit tests for CVaR optimizer | 5 |

### Existing files extended

| File | Change | Iteration |
|------|--------|-----------|
| `src/energy_trading/merit_order/residual_price_curve.py` | Add `ImportConditionedResidualPriceCurve` class (import_high / import_low split, same `fit`/`predict` interface) | 4 |
| `src/energy_trading/forecast/models/ml/mlforecast_xgboost.py` | Add `MLForecastXGBoostWithNWP` subclass or `nwp_covariate_cols` constructor parameter | 6 |

### Not changed

- `IForecaster` / `IForecasterWithCovariates` (no new abstraction layers)
- `ForecastValidator` (evaluation protocol unchanged)
- `SimpleBatterySimulator` (PnL evaluator unchanged)
- `BatteryOptimizer` / `VectorizedBatteryOptimizer` (deterministic path unchanged)
- `NonAnticipatativeStochasticOptimizer` (extended via inheritance, not modified)

---

## 6. Required Plots Per Iteration

### Iteration 1 (cap audit + fetch)
1. `01_wind_onshore_cap_over_time.png` — monthly median gen_wind_onshore / cap_wind_onshore ratio with ±IQR band; shade post-2019 window
2. `02_wind_offshore_cap_over_time.png` — same for offshore; mark fraction of hours with gen > cap
3. `03_nwp_cloudcover_timeseries_sample.png` — 30-day sample of cloud cover vs gen_solar / cap_solar on same axes
4. `04_nwp_wind_speed_100m_timeseries_sample.png` — 30-day sample of NWP wind speed vs gen_wind_onshore MW
5. `05_nwp_radiation_timeseries_sample.png` — direct_radiation + diffuse_radiation vs gen_solar for one summer week

### Iteration 2 (solar NWP)
All 5 mandatory forecast plots (per autoresearch.md requirements):
1. `plot_forecast_diagnostics.png` (ForecastValidator.plot_diagnostics())
2. `forecast_vs_actual_best_median_worst_fold.png`
3. `wape_by_fold.png`
4. `residual_by_hour_and_month.png`
5. `scatter_forecast_vs_actual.png`

Additional:
6. `feature_importance_ridge_coefficients.png` — bar chart of Ridge coefficients by feature name, sorted by |coefficient|
7. `wape_improvement_ridge_vs_nwp_ridge_by_fold.png` — grouped bar: WAPE with/without NWP per fold

### Iteration 3 (wind NWP)
5 mandatory forecast plots for onshore + 5 for offshore = 10 base plots, plus:
11. `wape_comparison_onshore_by_model.png` — Ridge / Ridge+NWP / RF+NWP by fold
12. `wape_comparison_offshore_by_model.png`
13. `causal_pipeline_pnl_with_nwp_inputs.png` — per-fold PnL bar comparing iter-09 baseline vs NWP-upgraded pipeline
14. `pnl_capture_ratio_bar.png` — single bar chart with locked baseline, iter-09, and NWP-upgraded causal pipeline

### Iteration 4 (residual curve + import conditioning)
1. `wape_comparison_synthesis_variants.png` — 4-variant × 10-fold matrix (faceted or grouped bars)
2. `price_synthesis_residual_by_import_regime.png` — import_high vs import_low fitted curves on same axes
3. `pnl_capture_by_variant_bar.png`
4. `forecast_price_vs_actual_best_median_worst_fold.png` (for best-performing variant)
5. `cumulative_pnl_by_variant.png` — cumulative EUR PnL over 10 folds for all 4 variants

### Iteration 5 (CVaR dispatch)
1. `dispatch_comparison_greedy_vs_mip_vs_cvar.png` — charge/discharge/SOC time series for one representative fold, one strategy per panel
2. `pnl_by_strategy_and_lambda.png` — grouped bar: greedy / det MIP / CVaR(0.1) / CVaR(0.2) per fold
3. `cvar_cost_vs_pnl_tradeoff.png` — scatter: (mean PnL, CVaR cost) for each lambda value
4. `charge_discharge_soc_overlay_best_fold.png` — battery operation detail for the best CVaR fold

### Iteration 6 (final evaluation)
All 3 mandatory price/PnL plots per autoresearch.md:
1. `forecast_price_vs_actual_by_fold.png` (one panel per fold, both causal and XGBoost+NWP variants)
2. `charge_discharge_overlay.png` — battery operation for representative folds
3. `cumulative_pnl_all_variants.png` — cumulative EUR PnL including locked baseline and current best reference lines

Additional:
4. `pnl_capture_ratio_summary_bar.png` — all variants: locked baseline, current best, causal+NWP+curve, XGBoost+NWP
5. `wape_by_fold_final_variants.png`
6. `feature_importance_xgboost_with_nwp.png` — XGBoost feature importances for variant B

---

## 7. Stop Conditions

### Per-iteration failure conditions

| Iteration | Failure signal | Action on failure |
|-----------|---------------|-------------------|
| 1 | NWP data fetch fails or alignment NaN fraction > 10% | Fix fetch (retry with smaller date range, inspect API response), do not proceed to iter 2 until aligned |
| 2 | Solar NWP WAPE improvement < 5 pp (stays > 38%) | Try 12h shift sensitivity; if still no improvement, proceed to iter 3 with original solar Ridge |
| 3 | NWP-upgraded causal pipeline PnL capture < 40% | Skip iters 4–5 (causal synthesis); go directly to iter 6 variant B (XGBoost+NWP only) |
| 4 | Best synthesis variant PnL < 50% | Note in log; still run iter 5 (CVaR is dispatch-layer, independent of synthesis quality) |
| 5 | CVaR MIP does not improve over deterministic MIP by ≥ 2 pp | Omit CVaR from iter 6 variant A; use deterministic dispatch |
| 6 | Neither variant beats 90.76% | Direction closes as exploratory; the XGBoost+NWP result becomes the new logged best regardless |

### Direction abandonment condition

Abandon the NWP causal direction entirely if, after iteration 4, the causal pipeline (variant A)
shows < 70% PnL capture AND the per-fold WAPE analysis shows that synthesis error (not renewable
forecast error) is the dominant remaining gap. In that case, proceed to iter 6 as a variant B
(XGBoost+NWP) standalone experiment and close the direction.

### Wind-specific stop condition

If wind onshore absolute-MW WAPE after NWP (iter 3) exceeds 50%, the wind forecast is data-limited
(likely requires higher-resolution NWP or multiple NWP grid points) rather than model-limited.
In that case: keep the NWP wind result as-is, document the data limitation, and do not attempt
further wind model iterations within this direction.

---

## 8. First Tasks for Claude Code (Iteration 1 Subagent)

The following three actions are sufficient to fully complete iteration 1. They are specified
precisely enough to execute without clarification.

**Action 1 — Wind cap column audit script**

Run the following audit and save output:

```python
# File: experiments/nwp_iter01_cap_audit_and_fetch.py
# Part A: cap column audit
import polars as pl, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, pathlib, datetime

DATA_PATH = "data/market/DE_LU_market_data_20150101_20251001.parquet"
OUT_DIR = pathlib.Path(f"experiments/results/nwp_iter01_cap_audit_and_fetch/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pl.read_parquet(DATA_PATH).filter(pl.col("start_time") >= pl.lit("2019-01-01").str.to_datetime())
for wind_col, cap_col in [("gen_wind_onshore", "cap_wind_onshore"), ("gen_wind_offshore", "cap_wind_offshore")]:
    ratio = (df[wind_col] / df[cap_col].replace(0, None)).alias("ratio")
    # plot monthly median gen/cap ratio; mark fraction > 1.0
    # save to OUT_DIR / f"01_{wind_col}_cap_over_time.png"
```

Save `cap_audit_summary.csv` with columns: `year_month`, `target`, `median_ratio`, `frac_above_1`,
`p25_ratio`, `p75_ratio`.

**Action 2 — Open-Meteo NWP fetch**

Execute a single HTTPS GET request to the Open-Meteo Historical Archive API. The exact URL is:

```
https://archive-api.open-meteo.com/v1/archive
  ?latitude=51.0&longitude=10.0
  &start_date=2019-01-01&end_date=2025-10-01
  &hourly=cloudcover,direct_radiation,diffuse_radiation,wind_speed_100m,wind_direction_100m,surface_pressure
  &timezone=UTC
```

Parse the JSON response (field `hourly`), convert to a Polars DataFrame with column
`time` as UTC datetime, and write to `data/nwp/open_meteo_DE_LU_2019_2025.parquet`.
Create the `data/nwp/` directory if it does not exist.

For the optional offshore fetch, repeat with `latitude=55.0&longitude=8.0` and save to
`data/nwp/open_meteo_north_sea_2019_2025.parquet`.

**Action 3 — Alignment validation**

Merge `open_meteo_DE_LU_2019_2025.parquet` with the market data parquet on UTC hour. Assert:
- Row count after inner join equals the expected number of hours (2019-01-01 to 2025-10-01 =
  approximately 58,872 hours; allow ±48 hours for DST edge effects).
- NaN fraction per NWP column < 2% (Open-Meteo historical archive rarely has gaps).
- Temporal alignment: confirm `time` column in NWP parquet covers the same range as
  `start_time` in market data.

Save `nwp_alignment_summary.csv` with per-column: `col`, `n_nan`, `nan_frac`, `min_val`, `max_val`,
`mean_val`. Print a warning if any column has `nan_frac > 0.02`.

These three actions, completed in sequence, constitute the full output contract for iteration 1
and unblock iteration 2 immediately.
