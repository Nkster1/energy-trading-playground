# Direction: Causal Merit-Order Modeling — Supply Stack, Demand, and Synthesised Price

**Status:** [done]
**Priority:** 1
**iteration_count:** 12
**max_iterations:** 12
**Goal:** Replace direct price forecasting with a causal pipeline that forecasts generation by plant type, forecasts demand, then synthesises the day-ahead price via an empirical merit-order curve. Beat the locked baseline (85.76% PnL capture) and the current best (90.76% from XGBoost + residual_load) with a model whose errors are interpretable in terms of physical drivers.

This is the **only active research direction.** All other workstreams (forecast_feature_engineering_v2, stochastic_program, cvar_optimization) are paused. This direction will run all 12 iterations regardless of intermediate PnL results — the value comes from explainability and extensibility, not just raw performance.

---

## Why this direction

In European day-ahead markets, the price is the marginal cost of the most expensive dispatched plant. If we know:
- The **available supply curve** (capacity by plant type, ordered by marginal cost)
- The **demand**
- The **stochastic shocks** to renewable supply (wind, solar)

we can in principle compute the price by intersecting demand with the supply stack. This reframes price forecasting as **two simpler forecasting problems** (per-plant-type generation, demand) plus a **deterministic synthesis step** (merit-order intersection).

The hypothesis: errors in this causal pipeline will be more diagnosable, and the structure is closer to the true data-generating process. Lag-based ML models on price directly are forced to re-learn merit-order structure from scratch every time fuel prices, capacity, or weather regime shift. A causal model decomposes those.

---

## Critical risks (read before any implementation)

These risks are large enough to wreck the workstream if ignored. Every iteration must respect them.

### R1 — Censored generation observations

Historical `gen_*` columns record **what was dispatched**, not **what was available**. For dispatchable plants (lignite, coal, gas, nuclear), generation is censored from above by demand minus cheaper supply. For renewables (wind, solar, run-of-river hydro), generation is **not** censored — they bid in at zero/negative marginal cost and are taken whenever available, only curtailed in extreme oversupply.

**Implication:** A naïve regression on `gen_lignite` predicts dispatched lignite, not available lignite. Using it directly in a merit-order intersection produces circular reasoning — you can't compute price from supply if your supply estimate already implicitly conditions on price.

**Mitigations available:**
1. **Forecast renewables as primary uncensored supply** (wind, solar, run-of-river, biomass, waste). These are the genuine forecasting targets.
2. **Treat dispatchable generation as residual** — it equals demand minus uncensored supply minus net imports. Do not forecast lignite/coal/gas/nuclear directly; derive them from the merit-order intersection.
3. **Capacity (`cap_*`) is the proper upper bound** for each plant type. Available dispatchable supply ≤ capacity (minus outages, ramp constraints). Use capacity to define the maximum reachable supply curve.

Iteration 1 must verify which `gen_*` series are censored vs uncensored using a simple test: regress `gen_X / cap_X` on price; if positive correlation, X is censored (dispatched more when price is high).

### R2 — Structural breaks

The merit order itself shifted dramatically between 2015 and 2025:
- **Nuclear:** 8.4 GW → 0 (final shutdown April 2023)
- **Lignite:** declining ~2-3% per year (carbon costs, planned phase-out)
- **Hard coal:** declining
- **Solar:** roughly tripled (~40 GW → ~90 GW)
- **Wind onshore + offshore:** roughly doubled (~50 GW → ~80 GW)
- **CO2 prices:** ~5 EUR/t (2015) → ~80 EUR/t (2024), shifts the merit order between coal and gas

**Implication:** Models trained on 2015–2020 data will systematically over-forecast nuclear, lignite, and hard coal generation, and under-forecast renewables. Both calibration windows AND target normalisation matter.

**Mitigations:**
1. **Use rolling windows ≤ 365 days** for generation forecasts. Older data is structurally different.
2. **Normalise generation targets by capacity** where capacity is meaningful (`gen_X / cap_X` is the **utilisation rate**). Capacity changes are explicit; utilisation is more stationary.
3. **Drop nuclear from the active model after 2023-04-15.** It is structurally zero. The historical data is informative for early periods only.

### R3 — Demand-side substitution and electrification

Demand itself is non-stationary. Heat pumps and EVs add load; industrial efficiency removes it; gas-to-power switching during 2022 energy crisis distorts patterns. Use rolling normalisation (e.g. demand relative to its 30-day mean) to capture residual structure rather than absolute level.

### R4 — Empirical merit-order curve is time-varying

The mapping from "residual demand" (demand minus uncensored supply) to price is not constant. Carbon costs shift coal-vs-gas crossover; gas crisis 2022 made gas the marginal plant much more often. We must either:
- Fit time-conditioned merit-order curves (e.g. one per quarter, or smoothed kernel regression with date as covariate), or
- Include CO2 price and gas price as features in the synthesis step

For the first iteration we will fit a simple monotone curve (residual demand → price) per quarter and inspect drift. Sophistication comes later.

### R5 — Don't reinvent infrastructure

The codebase already has:
- `IForecaster` interface (`src/energy_trading/forecast/models/base.py`) — works on any `(ds, target)` polars DataFrame
- `ForecastValidator` (`src/energy_trading/evaluation/forecast_validator.py`) — generic over `quantity_name`
- `MLForecastXGBoost` and quantile variant — reusable for any target
- `simulated_trading_pnl` — operates on actual price + predicted price arrays

**Every new forecaster must implement `IForecaster`. Every evaluation must use `ForecastValidator`.** Do not write custom training loops.

### R6 — Data window policy: descriptive history vs. current-market modelling

Use the full 2015–2025 dataset for **descriptive structural analysis**: long-run generation mix,
capacity evolution, plant exits, and structural-break discovery. Those older years are valuable for
understanding how the market changed.

Use **post-2019 data by default** for forecasting experiments, censoring diagnostics, empirical
bid-price calibration, and merit-order validation. The reason is not that pre-2019 data is useless;
it is that it mixes incompatible market/accounting regimes:
- The Austria/DE-LU bidding-zone split around 2018 creates discontinuities in hydro and capacity
  accounting.
- Early `cap_*` columns produce severe `gen/cap > 1` anomalies for multiple plant types, especially
  dispatchable plants.
- The current target regime is the post-nuclear-exit, high-renewables, gas-marginal DE-LU market;
  older samples can bias current forecasts and supply-stack calibration.

If an iteration uses pre-2019 data for modelling/calibration, it must justify why and include a
sensitivity plot or table comparing pre-2019, post-2019, and/or rolling-window results.

---

## Codebase scaffolding (mandatory layout)

To minimise architectural improvisation by Sonnet subagents, the following module layout is **prescribed in advance**. Each iteration adds files to this layout; structure is not invented mid-iteration.

```
src/energy_trading/
├── merit_order/
│   ├── __init__.py
│   ├── plant_taxonomy.py       # plant type categories, censored vs uncensored, ranking
│   ├── supply_stack.py         # build empirical supply curve, intersect with demand
│   └── price_synthesis.py      # MeritOrderPriceSynthesiser (combines supply + demand + curve)
│
├── forecast/
│   ├── models/
│   │   ├── linear/             # NEW: linear-model directory (parallels statistical/ and ml/)
│   │   │   ├── __init__.py
│   │   │   └── ridge_forecaster.py   # RidgeForecaster (IForecaster impl, sklearn Ridge over engineered features)
│   │   ├── statistical/        # existing
│   │   └── ml/                 # existing — keep XGBoost here
│   └── ... (existing files unchanged)
│
└── analysis/                   # NEW: pure-analysis utilities (no forecasting state)
    ├── __init__.py
    ├── generation_profiles.py  # historical aggregations: by year, week, hour-of-day
    └── censoring_diagnostics.py # tests for which gen_* series are censored
```

Tests:
```
tests/
├── test_merit_order_supply_stack.py
├── test_merit_order_price_synthesis.py
├── test_ridge_forecaster.py
└── test_analysis_generation_profiles.py
```

Experiment scripts go under `experiments/`:
```
experiments/
├── merit_order_iter01_historical_analysis.py
├── merit_order_iter02_price_per_plant_type.py
├── ... (one per iteration)
└── results/
    └── merit_order_iter*/        # per-iteration output directory
```

**Naming convention:** every experiment script writes its outputs to `experiments/results/merit_order_iter{NN}_{slug}/{timestamp}/` — parallel to the existing convention. Plots go to `experiments/plots/merit_order_iter{NN}/`.

---

## Plant taxonomy (fixed, used by all iterations)

This taxonomy is the single source of truth for which columns belong to which category. Implement once in `merit_order/plant_taxonomy.py`:

```python
# Renewables — uncensored, weather-driven, marginal cost ~0
RENEWABLES_UNCENSORED = [
    "gen_solar",
    "gen_wind_onshore",
    "gen_wind_offshore",
    "gen_hydro_run_of_river",
    "gen_biomass",
    "gen_waste",
    "gen_other_renewable",
    "gen_geothermal",
]

# Dispatchable fossils — censored by demand, ordered roughly by marginal cost
DISPATCHABLE_FOSSILS = [
    "gen_lignite",       # cheapest fossil
    "gen_hard_coal",
    "gen_fossil_gas",
    "gen_oil",           # peaker, rarely dispatched
    "gen_coal_gas",      # industrial coke gas, niche
]

# Storage / flexible — bidirectional, treat separately
FLEXIBLE = ["gen_hydro_pumped", "gen_hydro_reservoir"]

# Special: structurally extinct after 2023-04-15
NUCLEAR_CUTOFF = "2023-04-15"
```

Capacity columns (`cap_*`) follow the same names. Plant ranking comes from `data/assumptions/price_ranking.csv` plus empirical adjustment (CO2-driven coal-vs-gas crossover).

---

## Iteration plan (12 iterations, dependency-ordered)

Each iteration is sized to fit one Sonnet subagent invocation. Each must produce a working script, a results file, and a RESULT block.

### Phase A — Analysis (iterations 1–3): understand the data

**Iter 1 — Historical generation mix evolution**
- Compute monthly mean generation per plant type, 2015–2025. Plot stacked area chart.
- Compute capacity evolution per plant type from `cap_*` columns. Plot.
- Compute utilisation rate `gen_X / cap_X` per month per plant. Identify which plants are growing/shrinking/extinct.
- **Deliverable:** `experiments/results/merit_order_iter01_historical_analysis/{ts}/`: stacked area plot, utilisation timeseries, summary CSV with year × plant_type × {mean_gen, mean_cap, mean_utilisation}.
- **No model training. Pure descriptive.**

**Iter 2 — Censoring diagnostic + per-plant-type implied price**
- For each `gen_X`, regress `gen_X` on `price` over rolling 90-day windows. Plants with persistently positive coefficient are censored (dispatched more when price is high).
- For each plant type, compute the empirical price distribution **conditional on that plant being marginal** — proxy: hours where `gen_X > 0.05 * cap_X` AND it is the most expensive dispatched plant in the merit ranking. Median price in that conditional set is the empirical "bid price" for plant X.
- Compare to LCOE ranges in `data/assumptions/price_ranking.csv`. Document mismatches.
- **Deliverable:** `experiments/results/merit_order_iter02_censoring_and_prices/{ts}/`: censoring classification per plant, empirical bid-price table, comparison plot.

**Iter 3 — Generation profile statistics**
- For each plant in `RENEWABLES_UNCENSORED + DISPATCHABLE_FOSSILS`, compute:
  - By year × week: mean, median, p25, p75, p10, p90, std, p75-p25 spread, p90-p10 spread
  - By year × day: same
  - By year × hour-of-day: same
- Save as a tidy long-format parquet: `(plant, group_by_level, period_value, statistic, value)`.
- Plot heatmaps (year × week of mean & spread) for the four highest-impact plants: solar, wind_onshore, wind_offshore, lignite.
- Quantitative-researcher commentary in markdown: which plants show seasonal patterns? Which show widening spreads (sign of growing variability)? Which patterns can be encoded as features?
- **Deliverable:** `experiments/results/merit_order_iter03_profiles/{ts}/`: parquet, heatmaps, commentary.md

### Phase B — Generation forecasting (iterations 4–7)

**Iter 4 — Ridge forecaster scaffolding + solar forecast (linear, deterministic)**

This iteration has TWO outputs: the reusable forecaster class AND the first concrete forecast.

(a) Implement `RidgeForecaster` in `src/energy_trading/forecast/models/linear/ridge_forecaster.py`:
- Implements `IForecaster`
- Direct multi-step (one Ridge per horizon, like `MLForecastXGBoost`)
- Configurable feature set via constructor: takes a `feature_builder: Callable[[pl.DataFrame], pl.DataFrame]` so different feature encodings can be plugged in without subclassing
- Default feature builder: cyclic hour, cyclic day-of-week, cyclic month, lag-24, lag-168, rolling-7-day mean of target
- Standard scaler on features (sklearn StandardScaler), Ridge with alpha CV-selected from `[0.1, 1, 10, 100]`
- Returns `ForecastResult` exactly like the XGBoost forecaster

(b) Use `RidgeForecaster` to forecast `gen_solar / cap_solar` (utilisation rate, not absolute MW) on 38h horizon. Convert back to MW by multiplying by current `cap_solar`. Evaluate via `ForecastValidator` on the standard 10-fold protocol.

- **Deliverable:** Ridge forecaster class with tests, solar forecast WAPE/RMSE per fold, plot.

**Iter 5 — Forecast remaining renewables (wind onshore, wind offshore, hydro RoR, biomass+waste combined)**
- Reuse `RidgeForecaster` from iter 4. Forecast each renewable's utilisation rate.
- Aggregate biomass + waste + other_renewable into a single "small_renewables" target (each is small individually; aggregating reduces noise).
- Per-target WAPE, bias-by-hour, residual analysis.
- Identify systematic biases (e.g. solar over-forecast during cloudy days, wind under-forecast during storm fronts).
- **Deliverable:** all renewable forecasts evaluated, bias diagnosis markdown.

**Iter 6 — Demand forecast (deterministic, linear)**
- Forecast `demand` directly (not utilisation; demand has no capacity ceiling).
- Features: cyclic hour/day/month, lag-24, lag-168, rolling 7-day mean, public holiday flag (DE/LU calendar — small lookup table is fine).
- Same evaluation: ForecastValidator, 10 folds, 38h horizon, WAPE/RMSE.
- **Deliverable:** demand forecast results.

**Iter 7 — Random forest upgrade for renewables and demand**
- For each target where the linear baseline shows systematic non-linear residuals, compare Ridge
  against `RandomForestRegressor` from sklearn. Same `IForecaster` contract — implement
  `RandomForestForecaster` next to `RidgeForecaster`.
- Include **solar as a control arm** even though Ridge is expected to remain strong:
  - target: `gen_solar / cap_solar` utilisation rate, same target convention as iter 4
  - compare Ridge vs RF on the same 10-fold protocol
  - also convert each utilisation forecast to total solar MW using `cap_solar` at the forecast
    timestamp and evaluate/plot against `gen_solar`
  - save per-fold solar forecast tables with `ds`, actual utilisation, forecast utilisation,
    `cap_solar`, actual MW, and forecast MW
  - keep Ridge unless RF improves mean WAPE and does not worsen the September/autumn folds
- Wind onshore and wind offshore must be evaluated as **absolute MW**, not utilisation rate,
  because iter 5 showed cap columns are unreliable.
- Demand remains `demand_relative = demand / rolling_7d_mean(demand)`.
- DO NOT switch globally. Only switch where RF clearly beats Ridge on mean WAPE, fold stability,
  and visual forecast-vs-actual diagnostics.
- **Deliverable:** comparison table (Ridge vs RF) for solar, wind_onshore, wind_offshore, and
  demand; solar utilisation and solar MW forecast outputs; saved diagnostics/forecast-vs-actual
  plots; decision rule recorded per target.

### Phase C — Empirical merit-order curve (iterations 8–9)

**Iter 8 — Build the supply stack and curve**

Implement `merit_order/supply_stack.py`:

```python
@dataclass(frozen=True)
class SupplyStack:
    """One time slice of available supply, ordered by marginal cost."""
    timestamp: datetime
    layers: list[tuple[str, float, float]]  # (plant_type, cumulative_capacity_mw, marginal_cost_eur_per_mwh)
    # layers[0] = cheapest first (renewables at ~0), layers[-1] = peakers

def build_supply_stack(
    timestamp: datetime,
    renewable_supply_mw: dict[str, float],   # actual or forecast renewable generation
    dispatchable_capacity_mw: dict[str, float],  # available capacity (cap_* minus outages, if known)
    plant_marginal_costs: dict[str, float],    # from price_ranking + CO2 adjustment
) -> SupplyStack: ...

def synthesise_price(stack: SupplyStack, demand_mw: float) -> float:
    """Intersect demand with supply stack. Returns marginal cost of marginal plant."""
```

Calibrate `plant_marginal_costs` from iter 2's empirical bid-price table (not LCOE literature). One marginal cost per plant per quarter, fitted by regressing observed price on plant-level dispatch.

Validate on historical data: take actual renewable generation, actual capacity, actual demand, synthesise price, compare to actual price. Report WAPE on synthesised price.

This is the **deterministic baseline for the causal pipeline.** It tells us how good price synthesis can be assuming perfect supply/demand knowledge.

- **Deliverable:** working synthesis function, historical validation WAPE, residual diagnosis (where does the merit-order assumption fail?).

**Iter 9 — Causal pipeline end-to-end (deterministic)**
- Compose: forecast renewables (iter 5/7) → forecast demand (iter 6/7) → build supply stack (iter 8) → synthesise price → evaluate via ForecastValidator and `simulated_trading_pnl`.
- Compare to locked baseline (85.76%) and v1 best (90.76%).
- Honest evaluation of where pipeline error comes from — but the direction continues regardless of results. Phase D (stochastic extension) follows unconditionally.
- **Deliverable:** PnL capture vs locked baseline, residual diagnosis at each pipeline stage.

### Phase D — Stochastic extension (iterations 10–12)

Phase D is mandatory. Run iterations 10, 11, and 12 even if iteration 9 underperforms. The core
hypothesis is that median/point forecasts cannot represent shortage-driven price spikes caused by
multiple simultaneous supply failures. Stochasticity is not optional; it is the main reason this
causal pipeline can become useful for dispatch.

**Iter 10 — Quantile renewable forecasts**
- Before designing the experiment, estimate runtime and model-count complexity. Document:
  `n_targets × n_quantiles × n_folds × n_horizons × model_cost`.
- Prefer a simple POC over a maximal XGBoost run. XGBoost can run very long; use fewer folds,
  fewer trees, fewer targets, or fewer scenarios when that is enough to test the stochastic idea.
- Prototype options to consider before implementation:
  - residual bootstrap around iter-7 point forecasts,
  - quantile regression forest / empirical leaf residuals for RF targets,
  - existing `MLForecastXGBoostMultiQuantile` only if runtime estimate is acceptable,
  - synthetic spike scenarios conditioned on scarcity/residual-demand buckets.
- Use structured branch brainstorming privately, then document only the chosen branch, rejected
  alternatives, and runtime reason. Do not dump long reasoning.
- **Deliverable:** first renewable stochastic forecast POC, coverage/calibration plots, and scenario
  samples. It is acceptable if this is not the final high-complexity XGBoost version.

**Iter 11 — Demand quantile forecast + scenario synthesis**
- Add demand uncertainty and joint scenario synthesis. Keep the POC small enough to run reliably.
- Sample a small scenario set first (`N=5-20`, depending on runtime): each scenario = renewable
  supply + demand + scarcity/surplus price synthesis.
- Preserve dependence structure. Options:
  - empirical copula over residual ranks,
  - block bootstrap by forecast origin / weather regime,
  - simple correlated Gaussian ranks as a temporary POC if needed.
- Scenarios must include upside price spikes. A median forecast cannot contain shortage spikes;
  scenario generation must explicitly create high-price tails from scarcity/residual-demand states.
- **Deliverable:** N price scenarios per forecast origin, coverage/calibration test, spike-tail
  diagnostics, and plots of scenario fan charts.

**Iter 12 — Full stochastic causal pipeline + final write-up**
- Plug the merit-order scenarios into the existing stochastic MIP. Start with the smallest viable
  scenario count and fold count; expand only if runtime is acceptable.
- Evaluate vs locked baseline, vs v1 best, vs deterministic causal pipeline (iter 9).
- Final summary: where in the pipeline does most error come from? Does stochastic causal dispatch
  capture shortage spikes better than point forecasts?
- **Deliverable:** final markdown summary, PnL result, spike-case plots, decision recommendation.

---

## Non-negotiable rules for every iteration

1. **Every forecaster is an `IForecaster`.** No bespoke training loops. No subclasses that bypass the interface.
2. **Every evaluation goes through `ForecastValidator`.** No hand-rolled walk-forward.
3. **Every numeric result is a delta vs the locked baseline (85.76%).** PnL deltas use `simulated_trading_pnl` with the canonical 10-fold protocol (forecast_hour=10, test_frequency_days=19, horizon=38h).
4. **`pytest` passes before and after every implementation step.** Revert and document on failure.
5. **No nuclear forecasting** — drop after 2023-04-15.
6. **Capacity-normalise renewable targets** unless there's a documented reason not to (e.g. solar uses `gen_solar / cap_solar` as target, not `gen_solar` directly).
7. **Every iteration writes to `experiments/results/merit_order_iter{NN}_{slug}/{timestamp}/`** and appends a `RESEARCH_LOG.md` entry.
8. **No new abstractions beyond the prescribed scaffolding.** If the iteration genuinely needs something not in the scaffolding, document why in the direction file before writing the code.
9. **Plots are mandatory outputs.** Every experiment must save all generated figures and list them
   in the direction file and summary. Forecast experiments must include saved forecast-vs-actual
   plots, fold-level error plots, and residual/bias diagnostics. Use `ForecastValidator.plot_diagnostics()`
   and `src/energy_trading/plot/` helpers before creating bespoke plotting code.
10. **Solar forecast experiments must report both utilisation and MW.** `gen_solar / cap_solar`
    is the preferred training target, but downstream merit-order synthesis consumes MW. Any solar
    forecast experiment must convert predicted utilisation back to MW with the forecast timestamp's
    `cap_solar`, evaluate both views, and save both utilisation and MW plots.
11. **Estimate complexity before expensive experiments.** Before running XGBoost, quantile models,
    stochastic scenarios, or MIP loops, write a short runtime estimate in the direction file:
    model count, fold count, horizon count, scenario count, expected runtime class, and why the
    chosen prototype is enough. Prefer a small POC first.
12. **Phase D is mandatory.** Iterations 10-12 must run after iter 9. Do not stop because the
    deterministic median/point pipeline underperforms. Shortage-driven price spikes require
    stochastic scenarios.
13. **Keep agent output short.** Final and intermediate messages should contain only what the user
    or next agent needs: result, files, tests, next action. Save detail in files, not chat.

---

## Research Questions

Per phase, in priority order:

**Phase A:**
- A1. Which `gen_*` series are censored vs uncensored? (Diagnostic test in iter 2.)
- A2. What is the empirical bid-price distribution per plant type?
- A3. Which plants show seasonal patterns vs trend patterns?

**Phase B:**
- B1. What WAPE can a linear utilisation-rate forecaster achieve per renewable type?
- B2. Where do linear forecasts fail (which residuals are non-linear)?
- B3. Does RF improvement on renewables justify the loss of interpretability?

**Phase C:**
- C1. How well does empirical merit-order synthesis recover historical prices given perfect supply/demand?
- C2. End-to-end with forecast supply/demand: does the causal pipeline beat 90.76%?

**Phase D:**
- D1. What is the marginal value of stochastic merit-order scenarios over deterministic?
- D2. Is causal pipeline complexity justified by PnL improvement?

---

## Current Approach

**Data-window policy:** Full 2015–2025 history is used for descriptive structural-break analysis.
Post-2019 data is the default for forecasting, censoring diagnostics, and merit-order calibration
because it avoids the Austria/DE-LU split and early capacity-accounting artifacts while matching
the current DE-LU market regime. Rolling windows ≤ 365 days remain preferred for actual model
training when the forecast target is current market performance.

**Iter 12 (2026-05-09):** Completed final stochastic causal dispatch POC. Complexity: 10 folds × 38h × 5 greedy strategies; no XGBoost, no retraining. MIP was skipped because the current multi-scenario MIP only enforces first-hour non-anticipativity, which is not a clean full-horizon dispatch benchmark. Strategies evaluated: deterministic iter-9 point forecast, scenario q50, scenario mean, q90 aggressive, and q10/q90 quantile-filtered greedy. Best strategy remains deterministic_primary: 686.63 EUR, 21.39% PnL capture, −64.37 points vs locked baseline and −69.37 vs v1 best. Stochastic greedy variants underperform badly: q90 aggressive 8.53%, scenario mean 7.67%, quantile-filtered 7.41%, q50 4.38%. Final conclusion: the causal stack is explainable but not competitive in current form. Main blockers are price synthesis error, wind/solar forecast error, and undercovered true spike hours. Script at `experiments/merit_order_iter12_stochastic_dispatch_final.py`. Results at `experiments/results/merit_order_iter12_stochastic_dispatch_final/20260509_184714/`.

**Iter 11 (2026-05-09):** Completed joint demand + renewable + price scenario synthesis POC. Complexity: 10 folds × 38h × 20 joint scenarios; no XGBoost, no retraining, no MIP. Chosen branch: block residual bootstrap from saved iter-9 component forecasts to preserve solar/wind/demand co-movement, then pass each scenario through the iter-8 stack; scarcity states receive sampled upside price-tail premia. Overall price quantile coverage q10/q50/q90 = 0.308/0.626/0.932. q90 overall coverage is good, but top-decile actual-price spike coverage is only 0.605, so the scenario generator still misses many real spike hours. Scenario marginal layers: scarcity dominates (2,959/7,600 scenario-hours), followed by fossil gas (2,360). This is good enough for iter 12 dispatch POC but not final calibration. Script at `experiments/merit_order_iter11_joint_price_scenarios.py`. Results at `experiments/results/merit_order_iter11_joint_price_scenarios/20260509_184351/`.

**Iter 10 (2026-05-09):** Completed first stochastic renewable forecast POC. Complexity: 3 targets × 10 folds × 38h × 3 quantiles × 20 scenarios; no XGBoost, no retraining, no MIP. Chosen branch: leave-one-fold-out residual bootstrap around saved iter-7 point forecasts, bucketed by target and forecast size. Rejected full XGBoost quantile sweep because it is too expensive for the first stochastic POC. Results: wind quantile calibration is usable for a prototype (wind_offshore coverage q10/q50/q90 = 0.121/0.503/0.853; wind_onshore = 0.153/0.461/0.879). Solar is undercovered, especially q90 (0.597 vs 0.9) and q10-q90 interval coverage only 0.484, showing solar needs stronger daylight/season/bucket conditioning. Produced component renewable scenarios and total-renewable scenario traces. This is supply uncertainty only; iter 11 must add demand uncertainty, dependence, and scarcity/spike-conditioned price scenarios. Script at `experiments/merit_order_iter10_stochastic_renewable_poc.py`. Results at `experiments/results/merit_order_iter10_stochastic_renewable_poc/20260509_183958/`.

**Iter 9 (2026-05-09):** Completed deterministic end-to-end causal pipeline POC using saved iter-7 component forecasts and iter-8 price synthesis. Complexity was kept small: 10 folds × 38h × 3 price variants, no retraining, no XGBoost, no stochastic scenarios, no MIP loop. Primary variant uses RF solar MW, Ridge wind_onshore MW, RF wind_offshore MW, RF demand MW, and rolling-mean hydro/small renewables. Result: forecast_primary price WAPE 54.18%, bias +28.59 EUR/MWh, greedy PnL 686.63 EUR, PnL capture 21.39% (−64.37 points vs locked baseline 85.76%). Perfect-input stack on the same folds gets price WAPE 27.49% and PnL capture 51.42%, so both synthesis error and component forecast error are large. Offshore Ridge sensitivity is nearly identical: 54.04% WAPE and 21.46% PnL capture. Main finding: deterministic point/median causal pipeline is not competitive, but this confirms the reason to continue Phase D; shortage/scarcity price spikes need scenarios. Script at `experiments/merit_order_iter09_causal_pipeline.py`. Results at `experiments/results/merit_order_iter09_causal_pipeline/20260509_183440/`.

**Iter 8 (2026-05-09):** Implemented deterministic supply-stack construction and historical price synthesis validation. Added `src/energy_trading/merit_order/supply_stack.py` with `SupplyStack`, `build_supply_stack()`, `synthesise_price()`, and `marginal_layer()`, plus 8 focused tests. Ran the "perfect physical inputs" validation: actual low-cost generation, actual demand, and actual available dispatchable/flexible capacity feed a quarterly calibrated stepwise merit-order stack. Historical validation WAPE is 29.94% post-2019 and 28.02% post-nuclear-exit, with positive bias of +9.28/+10.85 EUR/MWh. Key finding: even with perfect supply/demand inputs, the deterministic step stack has a substantial price-synthesis error floor. Scarcity remains a large assigned layer (14,676 hours) even after using `max(cap, actual_generation)` and adding hydro reservoir, pumped hydro, and other generation; this points to missing imports/exports, storage/arbitrage behavior, within-plant bid heterogeneity, and capacity-accounting limits. Script at `experiments/merit_order_iter08_supply_stack_curve.py`. Results at `experiments/results/merit_order_iter08_supply_stack_curve/20260509_175543/`.

**Iter 7 (2026-05-09):** Completed the Ridge-vs-RandomForest control comparison for solar, wind_onshore, wind_offshore, and demand with the canonical 10-fold, 38h, forecast_hour=10 protocol. Implemented and verified `RandomForestForecaster` as a direct multi-step `IForecaster` sibling of `RidgeForecaster`. RF clearly wins solar and demand: solar utilisation WAPE falls from Ridge 43.46% ± 4.74% to RF 6.79% ± 4.04%, solar MW WAPE falls from Ridge 58.49% ± 6.26% to RF 32.28% ± 10.14%, and demand_relative WAPE falls from Ridge 18.05% ± 1.24% to RF 2.96% ± 1.13%. Wind_onshore should remain Ridge for now (84.25% ± 63.71% vs RF 92.28% ± 79.43%). Wind_offshore selects RF by mean WAPE (118.27% ± 92.41% vs Ridge 119.38% ± 81.42%) but the improvement is only 1.11 points and variance worsens, so treat that switch as low confidence and keep a Ridge/RF sensitivity in iter 8. Solar diagnostics confirm the target is strongly non-linear and zero-inflated: Ridge overpredicts night/low-utilisation buckets, while RF learns the day/night envelope and high-utilisation regime. Script at `experiments/merit_order_iter07_rf_upgrade.py`. Results at `experiments/results/merit_order_iter07_rf_upgrade/20260509_143020/`.

**Iter 6 (2026-05-09):** Forecasted `demand` (absolute MWh) via rolling normalisation: target = `demand_relative = demand / rolling_7d_mean(demand)`, forecast with RidgeCV, then scale back to MW. Feature set: sin/cos hour, sin/cos day-of-week (period 168h), sin/cos day-of-year, lag-24h, lag-168h, rolling_7d_mean_norm, is_holiday (hardcoded DE/LU calendar 2019–2026). Mean WAPE = 18.16% ± 1.25% on demand_relative — significantly better than solar (43.46%) and wind (69%+). Folds extremely consistent (range: 16.67%–20.85%), indicating demand is highly predictable with linear cyclic features. Mean normalised bias = −0.03 (tiny under-forecast). Critical bias-by-hour finding: large systematic bias in absolute MW at certain hours — positive bias +35k–49k MW at 01:00–03:00 UTC (model over-forecasts night-time low-demand hours), negative bias −22k–30k MW at 19:00–21:00 UTC (model under-forecasts evening peak). This is a genuine intraday non-linearity: the demand evening peak is sharper and more variable than the cyclic features encode. Bias-by-day-of-week shows negative residuals (under-forecast) most working days and near-zero on weekends — the holiday flag partially captures weekday suppression but may not distinguish school-year vs holiday periods. Script at `experiments/merit_order_iter06_demand_forecast.py`. Results at `experiments/results/merit_order_iter06_demand_forecast/20260509_123046/`. No new source files (106 tests passing).

**Iter 5 (2026-05-09):** Evaluated remaining renewables using `RidgeForecaster`. Critical finding: cap columns for hydro RoR, wind offshore, and small renewables (biomass, waste, geothermal, other) are severely unreliable (gen >> cap), making utilisation rates always ~1.0 after clipping. Wind onshore cap is partially reliable but still 32% of hours exceed cap (util > 1.0 before clipping). Wind offshore cap is 60% clipped. Effective WAPEs: wind_onshore 69.18% ± 44.81%, wind_offshore 60.45% ± 40.22%, hydro_ror 0.87% ± 0.04% (trivially near-constant at 1.0), small_renewables 0.98% ± 0.03% (same artifact). Wind WAPE is high due to: (1) extreme synoptic events causing fold 2 and fold 9 spikes (WAPE 150-166%), (2) biased utilisation targets where cap is too small. Key design change for iter 6+: use **absolute generation (MW)** as target for wind, hydro, and small renewables — not utilisation rate. Only solar has a valid cap column (gen/cap well-behaved, mean=0.432, frac>1.0 very rare). Wind bias-by-hour for onshore shows systematic under-forecast at 10:00–16:00 UTC (daytime hours, mean_residual −0.05 to −0.13) and slight over-forecast at overnight hours — consistent with the model predicting low-wind days too high when training sees mean diurnal patterns. Wind offshore has persistent positive bias at all hours (~+0.05 to +0.16), consistent with a target that is censored at 1.0 (model cannot predict above 1.0 but actual can). Results in `experiments/results/merit_order_iter05_renewable_forecasts/20260509_121934/`. Script at `experiments/merit_order_iter05_renewable_forecasts.py`. No new source files needed (reused RidgeForecaster, 106 tests passing).

**Iter 4 (2026-05-09):** Implemented `RidgeForecaster` (DMS, one RidgeCV per horizon, StandardScaler, sin/cos hour, sin/cos doy, lag-24, lag-168, rolling-7d mean features). Forecasted `gen_solar / cap_solar` (utilisation rate, clipped [0,1]) on post-2019 data with 10-fold walk-forward validation. Key bug found and fixed: the original predict loop built features for each future timestamp independently (autoregressive), which caused compounding error. The correct DMS approach builds features at the **forecast origin** only and applies each horizon model independently. Mean WAPE = 43.46% ± 4.74%. September folds show higher WAPE (50–54%) than summer folds (39–45%), consistent with autumn transition: lower solar angle, increased cloud variability. Results in `experiments/results/merit_order_iter04_solar_forecast/20260509_121008/`. Implemented `src/energy_trading/forecast/models/linear/ridge_forecaster.py` with 18 new tests.

**Iter 3 (2026-05-09):** Post-2019 data (59,159 rows). Computed year×week, year×hour, and hour-of-day generation statistics for all RENEWABLES_UNCENSORED + gen_fossil_gas. Saved 34,398-row long-format parquet. Key findings: solar IQR widening at +6,211 MW/year (capacity growth); wind_onshore IQR +784 MW/year; solar intraday peak at 11:00 UTC; gas peak at 17:00 UTC (residual-load ramp). Ridge forecaster feature set for iter 4 identified: sin/cos hour, sin/cos day-of-year, lag-24h, lag-168h, rolling-7d mean utilisation. Results in `experiments/results/merit_order_iter03_profiles/20260509_115749/`. Implemented `src/energy_trading/analysis/generation_profiles.py` with `compute_generation_profiles()`.

**Iter 2 (2026-05-09):** Post-2019 data (59,159 rows). Ran Pearson correlation of gen/cap vs price for all 14 plant types. Classified each plant as CENSORED / UNCENSORED / ANTI_CORRELATED. Computed empirical bid prices using the marginal-plant proxy. Results in `experiments/results/merit_order_iter02_censoring_diagnostic/20260509_115001/`. Implemented `src/energy_trading/analysis/censoring_diagnostics.py` with `compute_censoring_correlation()`, `classify_censoring()`, and `compute_all_censoring_correlations()`.

**Iter 1 (2026-05-09):** Loaded `DE_LU_market_data_20150101_20251001.parquet` (94,224 rows × 62 cols). Computed monthly mean generation, capacity, and utilisation rate per plant type 2015–2025. All 16 `gen_*` columns and all 16 matching `cap_*` columns are present — zero missing. Created stacked area chart of generation mix, capacity evolution chart, and utilisation rate timeseries for top plants. Results in `experiments/results/merit_order_iter01_historical_analysis/20260509_114141/`. Created prescribed module scaffolding: `src/energy_trading/merit_order/` (+ `plant_taxonomy.py`), `src/energy_trading/analysis/`, `src/energy_trading/forecast/models/linear/`.

## Potential Pitfalls

The R1–R5 list above is the current pitfall set. Subagents may add to it; do not remove.

## Experiments

### Iter 12 — Stochastic causal dispatch final POC (2026-05-09)

Script: `experiments/merit_order_iter12_stochastic_dispatch_final.py`
Results: `experiments/results/merit_order_iter12_stochastic_dispatch_final/20260509_184714/`

Complexity:
- 10 folds × 38h × 5 greedy strategies.
- No XGBoost, no retraining.
- MIP skipped: current stochastic MIP only enforces first-hour non-anticipativity.

Outputs produced:
- `dispatch_price_inputs.parquet`
- `dispatch_strategy_metrics.csv`
- `dispatch_fold_metrics.csv`
- `summary.txt`

Plots saved:
- `plots/plot_strategy_pnl_capture_and_cumulative.png`
- `plots/plot_dispatch_price_inputs_fold10.png`
- `plots/plot_per_fold_capture.png`

**Key result:** deterministic_primary is still best: 686.63 EUR, 21.39% PnL capture, −64.37 points vs locked baseline. Stochastic greedy variants are worse: q90 aggressive 8.53%, scenario mean 7.67%, quantile-filtered q10/q90 7.41%, q50 4.38%.

**Final conclusion:** current causal merit-order pipeline is explainable but not competitive. Stochasticity alone does not rescue the pipeline while synthesis error, wind/solar forecast error, and spike undercoverage remain large.

### Iter 11 — Joint demand/renewable price scenarios (2026-05-09)

Script: `experiments/merit_order_iter11_joint_price_scenarios.py`
Results: `experiments/results/merit_order_iter11_joint_price_scenarios/20260509_184351/`

Complexity:
- 10 folds × 38h × 20 joint scenarios.
- No XGBoost, no retraining, no MIP.
- Block residual bootstrap preserves component co-movement.
- Scarcity states receive sampled upside price-tail premia.

Outputs produced:
- `joint_component_price_scenarios.parquet`
- `price_quantile_forecasts.parquet`
- `price_quantile_coverage.csv`
- `spike_tail_diagnostics.csv`
- `scenario_marginal_layer_counts.csv`
- `summary.txt`

Plots saved:
- `plots/plot_price_scenario_fan_fold10.png`
- `plots/plot_price_coverage_and_q90_scatter.png`
- `plots/plot_layer_distribution_and_tail_premium.png`
- `plots/plot_scenario_price_vs_residual_demand.png`

**Key result:** price q10/q50/q90 coverage = 0.308/0.626/0.932. Overall q90 coverage is good, but q10/q50 are too high and the distribution is conservative.

**Spike result:** top-decile actual price threshold is 130.53 EUR/MWh. q90 covers only 0.605 of these spike hours. Tail scenarios help, but not enough for true shortage spikes.

**Decision:** Iter 12 should use these scenarios for a small stochastic dispatch POC and report residual spike risk. Do not expand scenario count unless runtime is trivial.

### Iter 10 — Stochastic renewable forecast POC (2026-05-09)

Script: `experiments/merit_order_iter10_stochastic_renewable_poc.py`
Results: `experiments/results/merit_order_iter10_stochastic_renewable_poc/20260509_183958/`

Complexity:
- 3 targets × 10 folds × 38h × 3 quantiles × 20 scenarios.
- No XGBoost, no retraining, no MIP.
- Leave-one-fold-out residual bootstrap around saved iter-7 point forecasts.

Outputs produced:
- `renewable_point_forecasts.parquet`
- `renewable_quantile_forecasts.parquet`
- `renewable_component_scenarios.parquet`
- `total_renewable_scenarios.parquet`
- `coverage_by_target_quantile.csv`
- `interval_metrics.csv`
- `summary.txt`

Plots saved:
- `plots/plot_quantile_coverage_and_width.png`
- `plots/plot_renewable_quantile_fans_fold10.png`
- `plots/plot_total_renewable_scenario_traces_fold10.png`
- `plots/plot_residual_distributions.png`

**Key result:** wind stochastic POC is acceptable; solar is undercovered. Coverage q10/q50/q90: wind_offshore 0.121/0.503/0.853, wind_onshore 0.153/0.461/0.879, solar 0.224/0.368/0.597. q10-q90 interval coverage: wind_offshore 0.732, wind_onshore 0.726, solar 0.484.

**Decision:** Iter 11 should keep the cheap bootstrap branch, add demand uncertainty and joint dependence, and add explicit scarcity/spike price-tail scenarios. Solar needs stronger conditioning than target/forecast-size bucket alone.

### Iter 9 — Deterministic causal pipeline end-to-end (2026-05-09)

Script: `experiments/merit_order_iter09_causal_pipeline.py`
Results: `experiments/results/merit_order_iter09_causal_pipeline/20260509_183440/`

Complexity:
- Reused saved iter-7 forecasts; no component retraining.
- 10 folds × 38h × 3 price variants.
- No XGBoost, no quantiles, no stochastic scenarios, no MIP loop.
- Enough for POC: tests deterministic composition and greedy PnL before Phase D.

Outputs produced:
- `price_forecasts.parquet`
- `component_forecasts_primary.parquet`
- `component_forecasts_offshore_ridge_sensitivity.parquet`
- `metrics_overall.csv`
- `metrics_by_fold.csv`
- `component_forecast_metrics.csv`
- `marginal_layer_counts.csv`
- `summary.txt`

Plots saved:
- `plots/plot_price_scatter_and_fold_wape.png`
- `plots/plot_price_trace_median_fold.png`
- `plots/plot_pnl_cumulative_and_capture.png`
- `plots/plot_primary_residual_by_horizon_hour.png`
- `plots/plot_primary_layer_and_residual_demand.png`

**Key result:** forecast_primary gets price WAPE 54.18%, bias +28.59 EUR/MWh, total greedy PnL 686.63 EUR, PnL capture 21.39%. This is −64.37 points vs the locked baseline capture (85.76%) and −69.37 points vs v1 best (90.76%).

**Error decomposition:** perfect_input through the same stack gets price WAPE 27.49% and PnL capture 51.42%. So deterministic stack/synthesis error is already large, and forecast-input error roughly doubles price WAPE. Component inputs: solar MW WAPE 34.20%, wind_onshore MW 58.93%, wind_offshore MW 81.31%, demand MW 3.15%.

**Offshore sensitivity:** switching wind_offshore from RF to Ridge barely changes results: 54.04% WAPE and 21.46% PnL capture. Offshore model choice is not the bottleneck.

**Decision:** deterministic point pipeline failed on PnL. Continue to iter 10-12 anyway; stochasticity is mandatory because median/point prices cannot represent shortage spikes.

### Iter 8 — Empirical supply stack and deterministic price synthesis (2026-05-09)

Script: `experiments/merit_order_iter08_supply_stack_curve.py`
Results: `experiments/results/merit_order_iter08_supply_stack_curve/20260509_175543/`

New source files:
- `src/energy_trading/merit_order/supply_stack.py` — `SupplyStack`, `build_supply_stack()`, `synthesise_price()`, `marginal_layer()`
- `tests/test_merit_order_supply_stack.py` — 8 focused tests

Outputs produced:
- `synthesised_prices.parquet` — hourly actual price, synthesised price, assigned marginal layer, residual, and residual demand
- `calibrated_marginal_costs.csv` — quarterly layer costs with source (`quarter_median` or `global_median`)
- `metrics_overall.csv` — post-2019 and post-nuclear-exit synthesis metrics
- `metrics_by_quarter.csv` — quarterly WAPE/MAE/RMSE/bias
- `metrics_by_marginal_layer.csv` — synthesis metrics by assigned marginal layer
- `marginal_layer_counts.csv` — assigned marginal layer distribution
- `summary.txt` — full text summary

Plots saved:
- `plots/plot_price_trace_last_21d.png`
- `plots/plot_price_scatter.png`
- `plots/plot_monthly_wape.png`
- `plots/plot_residual_by_hour.png`
- `plots/plot_marginal_layer_distribution.png`
- `plots/plot_quarterly_marginal_costs.png`
- `plots/plot_residual_vs_residual_demand.png`

**Key result:** With perfect physical inputs, the deterministic stepwise merit-order synthesiser achieves WAPE 29.94% post-2019 and 28.02% post-nuclear-exit. This is the price-synthesis error floor before adding forecast error in iter 9.

**Important implementation choice:** For historical validation, dispatchable/flexible available capacity is `max(cap_*, actual gen_*)`, not raw `cap_*`, because earlier iterations showed capacity columns can understate actual available generation. Flexible/other layers (`gen_hydro_reservoir`, `gen_hydro_pumped`, `gen_other`) are included so the stack does not falsely push those hours into fossil scarcity.

**Main finding:** The stepwise stack overpredicts price on average (+9.28 EUR/MWh post-2019; +10.85 EUR/MWh post-nuclear-exit). Scarcity remains the second-largest assigned layer (14,676 hours), and renewable-surplus hours have very high WAPE because negative-price behavior is not captured by a single quarterly low-cost layer. Iter 9 should keep these diagnostics visible and should not interpret end-to-end misses as only generation/demand forecast error.

### Iter 7 — RandomForest upgrade/control comparison (2026-05-09)

Script: `experiments/merit_order_iter07_rf_upgrade.py`
Results: `experiments/results/merit_order_iter07_rf_upgrade/20260509_143020/`

Outputs produced:
- `comparison_table.csv` — one row per target with Ridge/RF mean WAPE, std WAPE, delta, and decision
- `per_fold_results.csv` — per-target, per-model, per-fold validation metrics
- `validation_points.parquet` — forecast-vs-actual validation points for plotting and downstream inspection
- `bias_by_horizon.csv`, `bias_by_hour.csv`, `bias_by_dow.csv` — residual diagnostics
- `solar_utilisation_and_mw_per_fold.csv` — solar utilisation and MW metrics for both models by fold
- `solar_binned_error_by_actual_utilisation.csv` — solar calibration/error by actual utilisation bucket
- `solar_fold_tables/` — per-fold solar tables with `ds`, actual/forecast utilisation, `cap_solar`, actual MW, and forecast MW
- `summary.txt` — full text summary and full saved-file inventory

Plots saved:
- `plots/plot_fold_wape_comparison_all_targets.png`
- `plots/plot_solar_fold_wape_utilisation_and_mw.png`
- `plots/plot_solar_scatter_utilisation_all_and_daylight.png`
- `plots/plot_solar_scatter_mw_all_and_daylight.png`
- `plots/plot_solar_binned_error_by_actual_utilisation.png`
- `plots/plot_solar_best_median_worst_mw_traces.png`
- `plots/plot_*_diagnostics.png`, `plots/plot_*_scatter.png`, `plots/plot_*_trace_fold*.png`, `plots/plot_*_bias_by_horizon.png`, and `plots/plot_*_bias_by_hour.png` for the target/model diagnostics

**Key result per target:**
| Target | Ridge WAPE | RF WAPE | Decision | Notes |
|---|---:|---:|---|---|
| solar utilisation | 43.46% ± 4.74% | 6.79% ± 4.04% | RF | RF learns the zero-inflated day/night envelope and high-utilisation regime |
| solar MW | 58.49% ± 6.26% | 32.28% ± 10.14% | RF | Downstream-facing physical output remains harder than utilisation |
| wind_onshore MW | 84.25% ± 63.71% | 92.28% ± 79.43% | Ridge | RF worsens both mean and variance |
| wind_offshore MW | 119.38% ± 81.42% | 118.27% ± 92.41% | RF, low confidence | Mean win is only 1.11 points and variance worsens |
| demand_relative | 18.05% ± 1.24% | 2.96% ± 1.13% | RF | Strong nonlinear intraday/holiday interactions |

**Decision for iter 8:** build the first supply stack using RF solar utilisation converted to MW, Ridge wind_onshore MW, RF demand_relative scaled back to MW, rolling means for hydro/small renewables, and a wind_offshore Ridge-vs-RF sensitivity because the RF improvement is marginal.

### Iter 6 — Demand forecast (deterministic, linear) (2026-05-09)

Script: `experiments/merit_order_iter06_demand_forecast.py`
Results: `experiments/results/merit_order_iter06_demand_forecast/20260509_123046/`

Outputs produced:
- `results_per_fold.csv` — 10 rows; per-fold WAPE, bias, MAE, RMSE (on demand_relative)
- `bias_by_hour.csv` — per-hour mean residual in absolute MW (24 rows)
- `bias_by_dow.csv` — per-weekday mean residual in absolute MW (7 rows)
- `plot_wape_per_fold.png` — WAPE bar chart per fold
- `plot_bias_by_hour.png` — bias profile by hour-of-day (absolute MW)
- `plot_bias_by_dow.png` — bias profile by day-of-week (absolute MW)
- `summary.txt` — full text summary with comparison vs solar/wind

**Key result:** Mean WAPE = 18.16% ± 1.25% on demand_relative.
Demand is more predictable than solar (43.46%) by a factor of ~2.4.
Large intraday bias: +49k MW at 02:00 UTC (night over-forecast), −30k MW at 20:00 UTC (evening under-forecast) — non-linear demand profile that Ridge cannot capture.
RF upgrade recommended for demand in iter 7.

### Iter 5 — Remaining renewables utilisation-rate forecast (2026-05-09)

Script: `experiments/merit_order_iter05_renewable_forecasts.py`
Results: `experiments/results/merit_order_iter05_renewable_forecasts/20260509_121934/`

Outputs produced:
- `results_summary.csv` — one row per target with mean_wape, std_wape, mean_bias
- `results_per_fold.csv` — per-target per-fold WAPE (40 rows: 4 targets × 10 folds)
- `bias_by_hour.csv` — per-target per-hour mean residual
- `plot_wape_comparison.png` — WAPE comparison bar chart
- `plot_bias_by_hour_utilisation_wind_onshore.png`
- `plot_bias_by_hour_utilisation_wind_offshore.png`
- `plot_bias_by_hour_utilisation_hydro_ror.png`
- `plot_bias_by_hour_utilisation_small_renewables.png`
- `summary.txt` — human-readable summary

**Key result per target:**
| Target | Mean WAPE | Std WAPE | Mean Bias | Root Cause |
|---|---|---|---|---|
| wind_onshore | 69.18% | ±44.81% | −0.039 | Cap unreliable (32% hours >1.0); synoptic spikes (folds 2,9) |
| wind_offshore | 60.45% | ±40.22% | +0.078 | Cap severely unreliable (60% hours clipped to 1.0); daytime over-forecast |
| hydro_ror | 0.87% | ±0.04% | +0.009 | Trivially constant: gen_mean/cap_mean = 1.645; clipping creates ~1.0 series |
| small_renewables | 0.98% | ±0.03% | +0.010 | Same as hydro_ror: all component gen >> cap; biomass 2.09x, geothermal 1.88x |

**Critical data quality finding (CAP COLUMN AUDIT):**
The following `cap_*` columns are severely unreliable (gen/cap mean > 1.0):
- `cap_hydro_run_of_river`: gen/cap mean = 1.645 (likely misses AT capacity removed at 2018 split)
- `cap_biomass`: gen/cap mean = 2.09 (capacity column understates actual)
- `cap_waste`: gen/cap mean = 1.70
- `cap_geothermal`: gen/cap mean = 1.88
- `cap_other_renewable`: gen/cap mean = 1.31
- `cap_wind_offshore`: gen/cap mean = 1.46 (60% of hours clipped)
- `cap_wind_onshore`: gen/cap mean = 0.845 (partially OK) but 32% hours still exceed cap

Only **`cap_solar`** is well-behaved (gen/cap mean = 0.432, minimal clipping).

**Implication for downstream iterations:** Do NOT use utilisation rate as target for wind, hydro RoR, or small renewables. Use **absolute generation (MW)** instead. The supply-stack in iter 8 will need to use either (a) raw MW forecasts directly or (b) a corrected capacity denominator (e.g. installed capacity from an external source such as ENTSO-E Transparency Platform capacity data — not the `cap_*` column in this parquet). The `cap_*` columns appear to report bidding-zone installed capacity for only a subset of plants or with a different accounting boundary than the actual dispatch data.

**Wind bias-by-hour analysis:**
- Wind onshore: systematic under-forecast at 10:00–16:00 UTC (mean_residual: −0.05 to −0.13). Model predicts too-low values during daytime calm periods relative to overnight patterns. Over-forecast at hours 0:00–07:00 (mean_residual +0.02 to +0.05). Net mean bias ~0 but large intra-day structure suggests non-linear diurnal interaction that Ridge cannot capture.
- Wind offshore: persistent positive bias at nearly all hours (+0.04 to +0.16), largest at 10:00–12:00 UTC. This is a direct artifact of cap-clipping: actual generation hits 1.0 (clipped) but model predicts values below 1.0, creating systematic under-forecast of actual-above-cap hours. The measured bias is inverted in sign because residual = forecast − actual; when actual is clipped high and forecast is below 1.0, residual is positive when actual is high. Actually: when actual=1.0 (many hours) and forecast = 0.8, residual = forecast − actual = −0.2. But we see +0.08 mean bias, so the model is over-forecasting on average — likely because in the 40% un-clipped hours (actual < 0.99), the model is trained to predict near 1.0.

**Decision for iter 7 (RF upgrade):**
Wind targets should be retrained on **absolute MW** in iter 7 using RandomForestForecaster. Both wind targets showed clear non-linear residuals. Hydro RoR and small renewables should be treated as near-constant or forecasted using simple persistence (they're structurally at near-100% utilisation when the cap is corrected). An alternative: treat these as known constants = their 7-day rolling mean generation.

### Iter 4 — Ridge forecaster + solar utilisation-rate forecast (2026-05-09)

Script: `experiments/merit_order_iter04_solar_forecast.py`
Results: `experiments/results/merit_order_iter04_solar_forecast/20260509_121008/`

Outputs produced:
- `results_per_fold.csv` — 10 rows; per-fold WAPE, bias, MAE, RMSE
- `summary.txt` — full text summary with interpretation
- `plot_wape_per_fold.png` — bar chart of WAPE per fold + scatter forecast vs actual
- `plot_forecast_sample.png` — sample forecast vs actual for the last fold (2025-09-28)

New source files:
- `src/energy_trading/forecast/models/linear/ridge_forecaster.py` — RidgeForecaster class
- `tests/test_ridge_forecaster.py` — 18 new tests (all passing; total 106 passing)

**Key result:** Mean WAPE = 43.46% ± 4.74% (expected range 30–50% without NWP). Summer folds best (39–40%), September folds worst (50–54%).

**Critical design note:** DMS predict must compute features at the forecast origin only (not per future step). Autoregressive feature building causes ~98% WAPE due to compounding errors in nighttime hours.

### Iter 3 — Generation profile statistics (2026-05-09)

Script: `experiments/merit_order_iter03_generation_profiles.py`
Results: `experiments/results/merit_order_iter03_profiles/20260509_115749/`

Outputs produced:
- `generation_profiles_long.parquet` — 34,398 rows; (plant, groupby_level, period_value, statistic, value)
- `heatmap_gen_solar_year_week.png` — strong seasonal arch, growing absolute MW
- `heatmap_gen_wind_onshore_year_week.png` — weak seasonal pattern, synoptic variability dominant
- `heatmap_gen_wind_offshore_year_week.png` — stronger winter bias than onshore
- `heatmap_gen_fossil_gas_year_week.png` — tracks residual load, no strong seasonal arch
- `intraday_profile_gen_solar.png` — sharp peak hour 11:00 UTC, zero at night
- `intraday_profile_gen_wind_onshore.png` — weak intraday variation, peak ~20:00 UTC
- `intraday_profile_gen_wind_offshore.png` — even weaker intraday cycle, peak ~19:00 UTC
- `intraday_profile_gen_fossil_gas.png` — clear ramp pattern: peak 17:00, min overnight
- `quantitative_researcher_notes.md` — full feature engineering recommendations
- `summary.txt` — key statistics

### Iter 2 — Censoring diagnostic + empirical bid prices (2026-05-09)

Script: `experiments/merit_order_iter02_censoring_diagnostic.py`
Results: `experiments/results/merit_order_iter02_censoring_diagnostic/20260509_115001/`

Outputs produced:
- `censoring_classification.csv` — 14 rows; Pearson r and classification per plant
- `empirical_bid_prices.csv` — median/P25/P75 price per plant when proxy-marginal
- `comparison_table.csv` — empirical bid price vs LCOE range from price_ranking.csv
- `plot_censoring_correlation.png` — sorted bar chart coloured by classification
- `plot_empirical_vs_lcoe.png` — scatter: empirical bid price vs LCOE midpoint
- `summary.txt` — full text summary

### Iter 1 — Historical generation mix evolution (2026-05-09)

Script: `experiments/merit_order_iter01_historical_analysis.py`
Results: `experiments/results/merit_order_iter01_historical_analysis/20260509_114141/`

Outputs produced:
- `monthly_gen.csv` — 2,064 rows (16 plants × 129 months)
- `monthly_cap.csv` — 2,064 rows
- `monthly_utilisation.csv` — 2,064 rows
- `yearly_summary.csv` — 176 rows (16 plants × 11 years)
- `plot_gen_area.png` — stacked area chart of generation mix
- `plot_cap_evolution.png` — capacity evolution by plant type
- `plot_utilisation.png` — utilisation rate timeseries for key plants
- `summary.txt` — text summary of findings

## Results

| Iter | Stage | Metric | Value | Delta vs locked baseline (85.76%) |
|---|---|---|---|---|
| — | (locked) | PnL capture | 85.76% | — |
| — | (v1 best) | PnL capture | 90.76% | +5.00% |
| 4 | Solar util-rate forecast | WAPE (10-fold mean) | 43.46% ± 4.74% | n/a (no PnL) |
| 5 | Wind onshore util-rate | WAPE (10-fold mean) | 69.18% ± 44.81% | n/a (cap unreliable, high variance) |
| 5 | Wind offshore util-rate | WAPE (10-fold mean) | 60.45% ± 40.22% | n/a (cap 60% clipped) |
| 5 | Hydro RoR util-rate | WAPE (10-fold mean) | 0.87% ± 0.04% | n/a (trivially constant ~1.0 due to bad cap) |
| 5 | Small renewables util-rate | WAPE (10-fold mean) | 0.98% ± 0.03% | n/a (trivially constant ~1.0 due to bad cap) |
| 6 | Demand (demand_relative) | WAPE (10-fold mean) | 18.16% ± 1.25% | n/a (no PnL — intermediate stage) |
| 7 | Solar RF utilisation | WAPE (10-fold mean) | 6.79% ± 4.04% | n/a (no PnL — intermediate stage) |
| 7 | Solar RF MW | WAPE (10-fold mean) | 32.28% ± 10.14% | n/a (no PnL — intermediate stage) |
| 7 | Wind onshore Ridge MW | WAPE (10-fold mean) | 84.25% ± 63.71% | n/a (no PnL — intermediate stage) |
| 7 | Wind offshore RF MW | WAPE (10-fold mean) | 118.27% ± 92.41% | n/a (marginal RF win; sensitivity needed) |
| 7 | Demand RF (demand_relative) | WAPE (10-fold mean) | 2.96% ± 1.13% | n/a (no PnL — intermediate stage) |
| 8 | Perfect-input price synthesis | Price WAPE (post-2019) | 29.94% | n/a (no trading PnL) |
| 8 | Perfect-input price synthesis | Price WAPE (post-nuclear-exit) | 28.02% | n/a (no trading PnL) |
| 9 | Perfect-input stack on canonical folds | Price WAPE / PnL capture | 27.49% / 51.42% | −34.34 points |
| 9 | Deterministic causal pipeline primary | Price WAPE / PnL capture | 54.18% / 21.39% | −64.37 points |
| 9 | Offshore Ridge sensitivity | Price WAPE / PnL capture | 54.04% / 21.46% | −64.30 points |
| 10 | Solar stochastic POC | q10/q50/q90 coverage | 0.224 / 0.368 / 0.597 | n/a |
| 10 | Wind offshore stochastic POC | q10/q50/q90 coverage | 0.121 / 0.503 / 0.853 | n/a |
| 10 | Wind onshore stochastic POC | q10/q50/q90 coverage | 0.153 / 0.461 / 0.879 | n/a |
| 11 | Joint price scenarios | q10/q50/q90 coverage | 0.308 / 0.626 / 0.932 | n/a |
| 11 | Joint price scenarios | top-decile q90 coverage | 0.605 | n/a |
| 12 | Deterministic primary dispatch | PnL capture | 21.39% | −64.37 points |
| 12 | Scenario q90 aggressive dispatch | PnL capture | 8.53% | −77.23 points |
| 12 | Scenario mean dispatch | PnL capture | 7.67% | −78.09 points |
| 12 | Quantile-filtered q10/q90 dispatch | PnL capture | 7.41% | −78.35 points |

## Analysis

### Iter 12 findings (2026-05-09)

**Protocol:** 10 folds × 38h × 5 greedy strategies. Strategies: deterministic iter-9 point forecast, scenario q50, scenario mean, q90 aggressive, q10/q90 quantile-filtered greedy. No XGBoost. No retraining. MIP skipped because the available multi-scenario MIP is not a clean full-horizon non-anticipative benchmark.

**Best strategy:** deterministic_primary remains best: 686.63 EUR, 21.39% PnL capture. This matches iter 9. It is still far below locked baseline 85.76% and v1 best 90.76%.

**Stochastic dispatch result:** stochastic greedy variants underperform: q90 aggressive 8.53%, scenario mean 7.67%, quantile-filtered q10/q90 7.41%, q50 4.38%. The scenario distribution is too biased/conservative to improve hour ranking.

**Final diagnosis:** stochasticity is directionally necessary for shortage spikes, but the current scenario generator is not good enough. The bottlenecks are upstream: price synthesis error, wind/solar forecast error, missing import/export/flexible supply layers, and spike-tail undercoverage.

**Decision:** Mark direction complete. Do not continue tuning this pipeline in its current form unless the next work explicitly targets the blockers below.

### Iter 11 findings (2026-05-09)

**Protocol:** 10 folds × 38h × 20 joint scenarios. No retraining. Block residual bootstrap samples solar, wind, and demand residuals together, preserving observed co-movement. Each scenario goes through the merit-order stack. Scarcity/high-demand states get sampled upside price-tail premia.

**Overall calibration:** q10/q50/q90 coverage = 0.308/0.626/0.932. q90 is close to target overall, but q10 and q50 are too high, so the distribution is conservative/upward shifted.

**Spike calibration:** top-decile actual price threshold = 130.53 EUR/MWh. q90 covers only 0.605 of spike hours. This is the key miss. Even with scarcity tail premia, the scenario generator does not yet represent true shortage spikes reliably.

**Scenario layer distribution:** scarcity dominates with 2,959/7,600 scenario-hours, followed by fossil gas 2,360. This confirms the scenario generator explores tight-stack states, but the tail magnitude/frequency is still not enough for the highest actual prices.

**Decision for iter 12:** Use these scenarios in a small stochastic dispatch POC. Report PnL vs deterministic iter 9 and residual spike risk. Do not tune calibration further before dispatch; the loop goal is to complete the stochastic pipeline.

### Iter 10 findings (2026-05-09)

**Protocol:** Reused saved iter-7 point forecasts. Built q10/q50/q90 and 20 scenarios per target/fold/horizon via leave-one-fold-out residual bootstrap. Residual pools are target-specific and forecast-size-bucketed. This is supply uncertainty only, not price scenarios.

**Complexity:** 3 targets × 10 folds × 38h × 3 quantiles × 20 scenarios. No XGBoost, no retraining, no MIP. This was the correct POC scale.

**Wind calibration is usable.** Wind_offshore q10/q50/q90 coverage = 0.121/0.503/0.853. Wind_onshore = 0.153/0.461/0.879. Both are close enough for a prototype, although q90 remains slightly undercovered.

**Solar calibration is poor.** Solar q10/q50/q90 coverage = 0.224/0.368/0.597; q10-q90 interval coverage = 0.484. The residual bootstrap is too narrow and too negatively biased for solar. Solar needs stronger conditioning: daylight-only, hour/season, capacity level, and possibly clear/cloudy regime proxy.

**Interval widths:** solar q10-q90 width 6.7 GW; offshore 17.9 GW; onshore 62.6 GW. Onshore interval is very wide but covers much better than solar. This matches the earlier finding that wind uncertainty is large and synoptic.

**Decision for iter 11:** Use these renewable scenarios as a starting point but do not trust solar tails. Add demand uncertainty, preserve cross-target dependence, and create scarcity-conditioned high-price scenarios. The point is not perfect renewable calibration yet; it is building the first joint price scenario generator.

### Iter 9 findings (2026-05-09)

**Protocol:** 10 canonical folds, 38h horizon, forecast_hour=10. Used saved iter-7 forecasts and iter-8 synthesis logic. Dispatchable availability still uses the iter-8 oracle proxy `max(cap_*, actual gen_*)` to avoid known cap-column artifacts, so this is a deterministic POC, not deployable production evaluation.

**Primary result:** deterministic causal pipeline is not competitive. Primary forecast price WAPE = 54.18%, bias = +28.59 EUR/MWh, greedy PnL = 686.63 EUR, PnL capture = 21.39%. Locked baseline is 85.76%; v1 best is 90.76%.

**Perfect-input comparison:** On the same folds, actual supply + actual demand through the same stack gets 27.49% price WAPE and 51.42% PnL capture. This means synthesis error alone is large, and forecast-input error roughly doubles price WAPE.

**Component forecast errors:** demand is good (3.15% MW WAPE). Solar MW remains material (34.20% WAPE and −14.9 GW mean bias). Wind is poor: onshore 58.93% WAPE, offshore 81.31% WAPE. Forecast errors push the stack into too-expensive layers and increase positive price bias.

**Marginal layers:** Primary forecast assigns scarcity in 175/380 hours and fossil gas in 139/380. Perfect input assigns scarcity in 154/380. Scarcity is still too frequent; it is a modeling bucket for missing imports/exports, storage/flexible behavior, and capacity/accounting gaps.

**Offshore sensitivity:** Ridge offshore does not matter materially: 54.04% WAPE and 21.46% capture vs primary 54.18% and 21.39%. Offshore model choice is not the bottleneck.

**Decision:** Do not spend Iter 10 improving deterministic point forecasts. Move to stochastic POC. The deterministic median/point pipeline cannot contain shortage-driven price spikes, and the trading result confirms point-price ranking is poor.

### Iter 8 findings (2026-05-09)

**Dataset and protocol:** Post-2019 DE_LU hourly data. Inputs are actual low-cost generation, actual demand, and actual dispatchable/flexible availability. This is not the end-to-end forecast pipeline; it validates the deterministic price-synthesis layer assuming perfect physical inputs.

**Model:** A quarterly calibrated, stepwise merit-order stack. Low-cost supply includes solar, wind, run-of-river hydro, biomass, waste, other renewable, geothermal, and nuclear before the 2023-04-15 exit. Dispatchable/flexible layers include hydro reservoir, pumped hydro, lignite, hard coal, fossil gas, coal gas, other, and oil. Historical available capacity is set to `max(cap_*, actual gen_*)` to avoid false scarcity from known cap-column underreporting. Layer prices are quarterly median observed prices by assigned marginal layer, with monotonicity enforced and global medians used for sparse quarter/layer combinations.

**Key result: 29.94% post-2019 price WAPE; 28.02% post-nuclear-exit.** This is a large but useful baseline: even with perfect supply/demand, a deterministic step stack leaves roughly 24-29 EUR/MWh MAE. The price-synthesis layer is therefore a major error source by itself.

**Bias:** The synthesiser overpredicts price by +9.28 EUR/MWh post-2019 and +10.85 EUR/MWh post-nuclear-exit. The stack is too coarse and too scarcity-prone. In practical terms, it often prices hours as if the marginal layer is tighter/more expensive than the actual day-ahead market cleared.

**Marginal layer distribution:** fossil gas is the largest layer (20,863 hours), followed by scarcity (14,676), hard coal (9,932), lignite (5,921), oil (2,378), renewable surplus (2,368), pumped hydro (1,364), other (936), coal gas (532), and hydro reservoir (166). Scarcity being the second-largest layer is not physically plausible as literal lost load; it is a proxy for missing imports/exports, storage, flexible demand, and capacity/accounting not represented in the local generation stack.

**Layer-specific errors:** fossil gas hours are the best-behaved large bucket (18.83% WAPE, small negative bias). Renewable-surplus hours are badly represented (93.96% WAPE), mostly because negative prices and renewable curtailment/bidding behavior cannot be captured by one quarterly low-cost price. Scarcity hours have 41.38% WAPE and +38.28 EUR/MWh bias, confirming that the scarcity layer is too blunt.

**Worst quarters:** 2019-2020 are much worse than later years (2020Q2 WAPE 148.54%). This is consistent with pre-crisis low-price/negative-price behavior and COVID demand disruption. The post-nuclear-exit subset is substantially cleaner and is the better current-market validation window for iter 9.

**Decision for iter 9:** Proceed to an end-to-end deterministic causal pipeline, but do not expect forecast improvements alone to beat the locked baseline until the synthesis layer is improved. Iter 9 should report error decomposition: generation/demand forecast error, price-synthesis error with actual inputs, and end-to-end price/PnL error. It should also retain all price-synthesis plots because visual inspection is essential here.

### Iter 7 findings (2026-05-09)

**Dataset and protocol:** Post-2019 data, canonical 10-fold walk-forward validation, forecast_hour=10, horizon=38h. Targets: solar as `gen_solar / cap_solar` plus MW conversion, wind_onshore and wind_offshore as absolute MW, demand as `demand_relative = demand / rolling_7d_mean(demand)`.

**Model:** `RandomForestForecaster` implemented as an `IForecaster` with direct multi-step horizon models, matching the Ridge DMS contract. The completed run used RF settings `n_estimators=64`, `max_depth=14`, `min_samples_leaf=24`, `max_samples=0.7`, `n_jobs=-1`.

**Solar: RF is a clear upgrade.** Utilisation WAPE improves from 43.46% ± 4.74% to 6.79% ± 4.04%. MW WAPE improves from 58.49% ± 6.26% to 32.28% ± 10.14%. The visual diagnostics explain why: solar is not just a smooth sinusoid plus noise; it is zero-inflated at night and often concentrated between roughly 0.4 and 1.0 utilisation in productive hours. Ridge overpredicts the zero/night bucket and underfits high-utilisation daylight shape. RF learns the discontinuity around night/day and the interaction between recent solar state, hour, and season.

**Solar MW remains materially harder than utilisation.** Multiplying utilisation by `cap_solar` weights errors by the physical output scale. RF's 32.28% MW WAPE is still a large physical-output error, but it is the correct downstream-facing quantity for the supply stack and is much better than Ridge's 58.49%.

**Demand: RF is a clear upgrade.** Demand_relative WAPE drops from 18.05% ± 1.24% to 2.96% ± 1.13%. The iter-6 intraday residual pattern was genuinely nonlinear: the evening peak, overnight floor, weekday/weekend effects, and holidays interact. RF captures those interactions without requiring manual interaction terms.

**Wind onshore: keep Ridge for now.** RF worsens mean WAPE (92.28% vs Ridge 84.25%) and increases fold variance. Without NWP input, absolute MW wind remains dominated by synoptic regime changes that lag/cyclic features do not forecast reliably. Ridge is the less bad, more stable choice for iter 8.

**Wind offshore: RF only wins by rule, not by confidence.** RF improves mean WAPE by only 1.11 points (118.27% vs Ridge 119.38%) while worsening standard deviation (92.41% vs 81.42%). Use RF if a single rule-based choice is required, but carry a Ridge/RF sensitivity into iter 8 because this difference is too small to treat as settled.

**Downstream decision for iter 8:** Use RF solar utilisation converted to MW, Ridge wind_onshore MW, RF demand_relative scaled back to MW, rolling-mean baselines for hydro/small renewables, and a wind_offshore Ridge-vs-RF sensitivity. The immediate next task is not more per-target forecasting; it is building and validating the supply stack/price curve with these forecast inputs.

### Iter 6 findings (2026-05-09)

**Dataset:** Post-2019, 58,992 rows (167 dropped for rolling mean NaN at start of window). Target: `demand_relative = demand / rolling_7d_mean(demand)`, range [0.30, 1.43], mean=1.0005.

**Model:** `RidgeCV` with features: sin/cos hour-of-day, sin/cos day-of-week (period 168h), sin/cos day-of-year, lag-24h, lag-168h, rolling_7d_mean_norm, is_holiday. Alpha CV from [0.1, 1, 10, 100].

**Key result: 18.16% ± 1.25% WAPE.** Demand is substantially more predictable than solar (43.46%) by a linear model. The range across folds is narrow (16.67%–20.85%), indicating stable generalisation — no fold-specific collapse like wind's synoptic spikes. Mean normalised bias = −0.03 (effectively unbiased in relative units).

**Per-fold WAPE table:**
| Fold | Date | WAPE |
|---|---|---|
| 1 | 2025-04-10 | 18.39% |
| 2 | 2025-04-29 | 19.15% |
| 3 | 2025-05-18 | 16.75% |
| 4 | 2025-06-06 | 20.85% |
| 5 | 2025-06-25 | 16.67% |
| 6 | 2025-07-14 | 19.00% |
| 7 | 2025-08-02 | 18.32% |
| 8 | 2025-08-21 | 17.68% |
| 9 | 2025-09-09 | 18.09% |
| 10 | 2025-09-28 | 16.68% |

**Systematic bias-by-hour (absolute MW, forecast − actual):**
Large intraday bias structure visible despite cyclic features:
- Hours 01:00–03:00 UTC: +35k to +49k MW (massive over-forecast of night-time low demand). This is the classic demand floor: actual overnight demand is lower than the cyclic model predicts because the training data contains evenings and weekends with moderate demand, and the model averages over all training hours. The rolling normalisation reduces but does not eliminate this.
- Hours 19:00–21:00 UTC: −22k to −30k MW (under-forecast of evening peak). The evening demand ramp is sharper than cyclic features encode. This pattern is consistent with the demand response to cooling load and cooking patterns that are non-linearly linked to the hour × season interaction.
- Hours 10:00–14:00 UTC: small positive bias (~+5k to +8k MW). Midday under-prediction may reflect solar-driven industrial demand reduction (heat pumps, industrial cooling) that the model conflates with demand reduction.
- Net daily cycle: clear U-shaped residual curve (over at night, under at evening peak) — textbook non-linear demand profile that a ridge linear model cannot fully capture with sin/cos encoding alone.

**Bias-by-day-of-week (absolute MW, ISO weekdays 1=Mon..7=Sun):**
- Tuesday (2): −9,924 MW (slight under-forecast)
- Wednesday (3): +9,080 MW (slight over-forecast)
- Thursday (4): −21,617 MW (under-forecast — possibly holiday effects concentrated Thursday Ascension/Unity Day)
- Friday (5): −9,771 MW
- Saturday (6): +2,729 MW (near-zero)
- Sunday (7): −767 MW (near-zero)
- Monday (1): −10,787 MW

Saturdays and Sundays show near-zero bias — the model handles weekend demand well. Weekday under-forecast is partially driven by holidays falling on working weekdays. The holiday flag captures the overall level drop but not the specific mid-week asymmetry.

**Comparison to other targets:**
| Target | WAPE | Notes |
|---|---|---|
| Demand (iter 6) | 18.16% ± 1.25% | Most predictable; cyclic structure dominant |
| Solar util-rate (iter 4) | 43.46% ± 4.74% | Cloud variability irreducible without NWP |
| Wind onshore util-rate (iter 5) | 69.18% ± 44.81% | Dominated by cap-data artifact + synoptic spikes |

Demand is ~2.4× more predictable than solar and ~3.8× more than wind at linear Ridge level. This is expected: demand has strong deterministic structure (weekly + annual cycle) and relatively small stochastic component (weather-driven ±5–10%), whereas solar and wind are weather-dominated.

**Decision for iter 7 (RF upgrade):**
- **Solar**: include as a control arm. Ridge is likely sufficient because the remaining error is
  cloud-cover variability without NWP, but this should be verified empirically. Compare RF vs Ridge
  on `gen_solar / cap_solar`; convert predicted utilisation back to total solar MW and report the
  MW forecast as the downstream-facing output; keep Ridge unless RF improves mean WAPE without
  degrading the late September/autumn folds.
- **Solar visual diagnostics**: solar is highly non-linear and zero-inflated (night hours near zero,
  daytime mass often between ~0.4 and 1.0 utilisation). Iter 7 must split the diagnostics into at
  least all-hours and daylight-only views. Required plots:
  - utilisation forecast-vs-actual scatter, with a separate daylight-only version
  - total MW forecast-vs-actual scatter, with a separate daylight-only version
  - best, median, and worst fold time-series plots in utilisation and MW
  - residual/bias by hour-of-day and by horizon
  - binned calibration/error by actual utilisation bucket: zero/night, 0-0.2, 0.2-0.4, 0.4-0.6,
    0.6-0.8, 0.8-1.0
  - fold-level WAPE for both utilisation and MW, with September/autumn folds clearly visible
- **Demand**: the intraday bias (−30k to +49k MW swings) shows clear non-linearity that Ridge cannot capture. A RandomForestForecaster would learn the interaction between `lag_24`, `is_holiday`, and `hour_sin/cos` needed to correctly model the evening peak vs overnight floor. RF upgrade for demand is RECOMMENDED in iter 7.
- The rolling normalisation is effective (WAPE 18% vs ~25% expected without it) — keep it.
- The is_holiday feature should remain; it reduces weekday residuals but its individual contribution is hard to quantify without ablation (iter 7 RF comparison will implicitly test this via feature importance).

### Iter 5 findings (2026-05-09)

**Dataset:** Post-2019, 59,159 rows. Four targets evaluated. No new source files added.

**Most important finding: cap column unreliability.**
The `cap_*` columns are severely unreliable for all targets except solar. This means:
1. Hydro RoR and small renewables are essentially constant at 1.0 after clipping — trivially predictable, zero informational content about actual generation variability.
2. Wind offshore is 60% clipped — the model has no signal to distinguish "strong wind" from "extreme wind" (both clip to 1.0), producing systematic bias.
3. Wind onshore is 32% clipped — partially useful but noisy.

**Wind high-variance WAPE interpretation:**
Folds 2 (2025-04-29, WAPE=156%) and 9 (2025-09-09, WAPE=152%) are extreme synoptic events where the model predicted persistent wind from lagged features, but actual was either a sudden calm or a storm. These folds alone inflate mean WAPE from ~45% to ~69%. The median WAPE across non-spike folds is approximately 41-43%, which is similar to the solar WAPE — suggesting both wind and solar have comparable intrinsic predictability without NWP.

**Decision tree for iter 7:**
- **Solar**: continue with utilisation rate (cap column is valid). Linear Ridge is probably adequate
  (WAPE 43.46%), but run RF as a control arm to verify that the conclusion is empirical, not assumed.
  Always convert utilisation forecasts back to total MW for downstream interpretation.
- **Wind onshore, wind offshore**: switch to absolute MW target. Use RandomForestForecaster (non-linear interactions between hour, month, and wind regime are expected). Consider capping lag features at physical generation max (empirical cap = max_gen_training window × 1.1).
- **Hydro RoR**: use 7-day rolling mean of absolute MW as forecast (near-constant residual dispatchable baseline). No forecasting model needed; include as a known slow-moving signal in the merit-order stack.
- **Small renewables**: same as hydro RoR — constant rolling mean. The 4 plants collectively provide near-constant ~21,000 MW of generation (biomass + waste + geothermal + other_renewable mean total).

**Linear residual non-linearity test (informal):**
Wind onshore bias by hour shows a clear non-linear intraday structure (negative bias daytime, positive bias overnight) despite cyclic hour features being included. Ridge cannot capture this interaction because it requires the product of wind_lag × sin(hour). This is a clear indication that a tree-based model (capturing interactions natively) would improve performance.

### Iter 4 findings (2026-05-09)

**Dataset:** Post-2019, 59,159 rows. Target: `gen_solar / cap_solar`, clipped [0,1], mean=0.311.
**Forecaster:** `RidgeForecaster` with default features (sin/cos hour, sin/cos doy, lag-24h, lag-168h, rolling-7d mean). 38h horizon, 10 folds.

**Key result: 43.46% ± 4.74% WAPE.** This matches the expected baseline for solar without NWP input.

**Per-fold WAPE pattern:**
| Period | WAPE | Observation |
|---|---|---|
| 2025-04 (fold 1) | 45.0% | Spring equinox — moderate solar, variable cloud |
| 2025-04 (fold 2) | 40.3% | Late spring — more predictable |
| 2025-05 (fold 3) | 41.3% | Late spring — consistent |
| 2025-06 (fold 4) | 39.7% | Early summer — lowest WAPE, high solar, more stable |
| 2025-06 (fold 5) | 39.9% | Early summer — consistent |
| 2025-07 (fold 6) | 39.3% | Peak summer — best performance |
| 2025-08 (fold 7) | 40.5% | Late summer — slight increase |
| 2025-08 (fold 8) | 44.6% | Late summer — worsening |
| 2025-09 (fold 9) | 50.4% | Early autumn — solar angle falling |
| 2025-09 (fold 10) | 53.7% | Late autumn onset — highest WAPE |

**Pattern interpretation:**
- Summer (Jun–Aug): WAPE ~39–41%. Peak solar season, but the cyclic features capture the flat amplitude well. The main error source is day-to-day cloud variability.
- Spring/early autumn: WAPE ~40–45%. Solar amplitude changes rapidly; lag-168h (same hour last week) misses the amplitude drift.
- Late September: WAPE 50–54%. The solar day shortens rapidly, and the model trained on longer summer days over-predicts evening hours.

**Critical bug fixed: DMS predict must use origin features, not per-step features.**

The initial predict implementation built features for each future timestamp separately (autoregressive), feeding predicted values into the lag window. This caused compounding errors: nighttime predictions of 0.2–0.5 (actual=0), resulting in ~98% WAPE (near-zero-forecast level). The correct DMS approach: build features at the forecast **origin** only (last row of training data), then apply all horizon models to the same origin feature vector. This fixed the prediction quality and matches how `MLForecastXGBoost` operates in DMS mode.

**Bias analysis:** Mean bias = +0.031 (slight over-forecast). Positive bias is consistent with the model predicting the seasonal mean utilisation rate, which averages over clear and cloudy days. In the autumn folds, the model over-predicts because it is trained on summer data with higher mean utilisation.

**Residual structure:** The dominant error source is cloud-cover variability. The model captures the deterministic solar envelope (daily and annual cycles) but cannot predict individual cloud events. This is the irreducible error floor without NWP input. The lag-168h feature helps capture weekly regime persistence (e.g., persistent high-pressure blocks), explaining the 6–10 percentage points improvement over a pure-cyclic model.

**Comparison to naive baselines:**
- Zero-forecast WAPE: ~100% (by definition, since WAPE = sum(|actual|)/sum(|actual|) when pred=0)
- Naive lag-168h: ~17.6% on the full dataset (but this is in-sample; out-of-sample would be higher)
- Our 43.5% Ridge WAPE is higher than the in-sample lag-168 baseline, suggesting the model is not overfitting but also not outperforming simple persistence on this specific 10-fold window at the end of the dataset. This is expected: the folds are all in 2025, where the model trained on 2019–2025 data may have stale lag features.

**Recommendation for iter 5 (wind forecasting):**
- Wind features should include lag-48h and lag-72h instead of lag-24h (synoptic scale, as confirmed in iter 3)
- Offshore wind should add cyclic month as a separate feature
- The same DMS bug would have affected wind — ensure the fixed predict method is used
- Rolling-72h mean for offshore (not 168h), as storms persist ~3 days

### Iter 3 findings (2026-05-09)

**Dataset:** Post-2019, 59,159 rows. 9 plants analysed. 34,398 profile rows.

**IQR spread trends (MW/year — sign of growing variability):**
| Plant | IQR trend | Interpretation |
|---|---|---|
| gen_solar | +6,211 MW/year | Capacity additions tripling → absolute variability soars |
| gen_wind_onshore | +784 MW/year | Moderate capacity growth + no clear trend stabilising |
| gen_wind_offshore | +72 MW/year | Still growing but offshore base is smaller |
| gen_fossil_gas | +441 MW/year | Residual-load spread grows with renewable variability |

**Intraday peak hours (mean generation, post-2019):**
| Plant | Peak hour (UTC) | Mean MW at peak | Min hour |
|---|---|---|---|
| gen_solar | 11:00 | 79,895 MW | 00–04 (~0 MW) |
| gen_wind_onshore | 20:00 | 51,044 MW | — (flat overnight) |
| gen_wind_offshore | 19:00 | 11,889 MW | — (very flat intraday) |
| gen_fossil_gas | 17:00 | 30,744 MW | overnight (follows demand ramp) |

**Key findings for feature engineering:**

1. **Solar is the most featurisable plant.** It has both a strong annual cycle (seasonal arch) and a strong intraday cycle (zero at night, peak at solar noon). Both cyclic encodings are highly informative. The IQR is widening at +6,211 MW/year — rolling windows ≤ 365 days are critical.

2. **Wind (onshore/offshore) has weak intraday structure.** The dominant variation is synoptic (3–7 day storm systems). This means lag-24h and lag-168h capture most autocorrelation, but lag-48h and lag-72h may also be valuable (wind front propagation timescale). Cyclic month is more important for offshore than for onshore (North Sea seasonal pattern).

3. **Fossil gas intraday profile mirrors residual load.** Peak at 17:00 UTC is the evening demand peak minus solar (which has set by 17:00). Morning ramp is 07:00–10:00. This is useful context for supply-stack calibration (iter 8), not for the iter 4 Ridge forecaster (which targets solar, not gas).

4. **Rolling training windows are mandatory.** The +6,211 MW/year IQR trend for solar means that data from 2019 has roughly half the variability of 2024 data. Training on 2019–2023 to forecast 2024 with a long window will systematically under-forecast variability.

**Feature set for Ridge solar forecaster (iter 4) — directly derived from profiles:**
1. `sin(2π · hour / 24)`, `cos(2π · hour / 24)` — sharp daily cycle
2. `sin(2π · doy / 365)`, `cos(2π · doy / 365)` — seasonal arch
3. `(gen_solar / cap_solar)(t-24)` — lag-24h utilisation rate (daily regime persistence)
4. `(gen_solar / cap_solar)(t-168)` — lag-168h utilisation rate (weekly structure)
5. `rolling_7d_mean(gen_solar / cap_solar)` — compressed recent level
6. Optional: `rolling_28d_std(gen_solar / cap_solar)` — variability regime

**For wind forecasters (iter 5):**
- Replace lag-24h with lag-48h and lag-72h as primary lags (synoptic timescale)
- Use `rolling_72h_mean` for offshore (fronts persist ~3 days over North Sea)
- Add cyclic month for offshore specifically

### Iter 2 findings (2026-05-09)

**Dataset:** Post-2019, 59,159 rows. Nuclear analysed on pre-2023-04-15 window (37,560 rows).

**Censoring classification (Pearson r of gen/cap vs price, threshold ±0.15):**

| Plant | r | Classification | Theory match? |
|---|---|---|---|
| gen_hard_coal | +0.592 | CENSORED | ✓ (dispatchable fossil) |
| gen_lignite | +0.495 | CENSORED | ✓ (dispatchable fossil) |
| gen_nuclear | +0.230 | CENSORED | SURPRISE — see below |
| gen_fossil_gas | +0.180 | CENSORED | ✓ (dispatchable fossil) |
| gen_waste | +0.158 | CENSORED | SURPRISE — see below |
| gen_other_renewable | +0.021 | UNCENSORED | ✓ |
| gen_geothermal | −0.034 | UNCENSORED | ✓ |
| gen_biomass | −0.068 | UNCENSORED | ✓ |
| gen_coal_gas | −0.075 | UNCENSORED | ✓ (niche, non-price-driven) |
| gen_oil | −0.128 | UNCENSORED | SURPRISE — see below |
| gen_solar | −0.135 | UNCENSORED | ✓ (weather-driven, near threshold) |
| gen_wind_offshore | −0.194 | ANTI_CORRELATED | ✓ (merit order shift) |
| gen_hydro_run_of_river | −0.248 | ANTI_CORRELATED | ✓ (zone split artifact + weather-driven) |
| gen_wind_onshore | −0.268 | ANTI_CORRELATED | ✓ (strongest inverse: wind→supply→price↓) |

**Classification counts:** CENSORED=5, UNCENSORED=6, ANTI_CORRELATED=3.

**Surprises:**
1. **gen_nuclear classified CENSORED (r=+0.230):** Nuclear was a near-baseload plant — not genuinely price-responsive — but in its final years (post-2021) its capacity was very small (<12 GW) and its few remaining hours appear correlated with high-price periods (possibly economic dispatch in stressed-grid situations). This is a small-sample / late-life artifact, not a genuine merit-order signal. Do not treat nuclear as dispatchable for forecasting purposes.

2. **gen_waste classified CENSORED (r=+0.158):** Barely above threshold. Waste incineration plants in Germany bid into day-ahead at near-zero marginal cost, but many have must-run obligations linked to waste management contracts. The slight positive correlation may reflect partial controllability at the margin (some operators can shift operations) rather than true price-responsiveness. Treat with caution — marginally CENSORED. Use UNCENSORED treatment to be conservative.

3. **gen_oil classified UNCENSORED (r=−0.128):** Theory says oil should be CENSORED (expensive peaker, dispatched only at high prices). The reason for near-zero correlation: gen_oil is dispatched extremely rarely (<5% of hours with any meaningful output) so the correlation is weak and noisy. The 59,118 "marginal hours" from the empirical bid price computation confirm the oil proxy logic was degenerate (all hours pass the condition vacuously). Oil bid prices are unreliable from this dataset.

4. **gen_solar near threshold (r=−0.135):** Solar's negative correlation is weaker than wind because solar peaks midday when industrial demand is also high, partially offsetting the supply-side price suppression. Wind shows a cleaner negative effect because it operates at all hours including overnight when demand is low.

**Empirical bid prices — key findings:**

The marginal-plant proxy produced degenerate results for many plants:
- **gen_oil:** 59,118 hours flagged as "marginal" (effectively all hours) — because oil is last in the merit order and the condition "all pricier plants at zero or at cap" is trivially satisfied (there are no pricier plants). Empirical price 71.76 EUR/MWh is meaningless (it's the unconditional mean price). LCOE says 250+ EUR/MWh; in reality oil is almost never marginal in DE-LU except in extreme scarcity. **The oil data is unreliable.**
- **Renewables (wind_offshore, hydro_ror, biomass, waste, geothermal, other_renewable):** Only 11 hours each — all the same hours (138.02 EUR/MWh). These are pathological hours where the entire supply stack above them was simultaneously zero or at cap. The proxy needs refinement for cheap plants. Numbers are not interpretable.
- **Reliable estimates (>30 hours, sensible conditions):** lignite (33 hrs, 138.0 EUR/MWh), hard_coal (34 hrs, 138.0 EUR/MWh), fossil_gas (83 hrs, 142.3 EUR/MWh). These are all high because the marginal proxy selects hours when pricier capacity is exhausted — these are stress hours. The 2022 energy crisis is likely dominating.

**Comparison to LCOE (EUR/MWh, converted from ct/kWh):**
- **Lignite:** empirical 138.0 vs LCOE 110–160 EUR/MWh → within range ✓. The LCOE range correctly captures the CO2-cost uplift.
- **Hard coal:** empirical 138.0 vs LCOE 130–200 EUR/MWh → within range ✓.
- **Fossil gas:** empirical 142.3 vs LCOE 110–220 EUR/MWh → within range ✓ (but sample is gas-crisis dominated).
- **Key insight:** All three fossil plant empirical bid prices cluster around 135–145 EUR/MWh. This is strongly influenced by the 2022 energy crisis where prices were uniformly high. **The marginal proxy is not separating plant-type bid prices — it is measuring the price level in high-stress hours.** Iter 8 (supply_stack.py) must use a better calibration method: time-conditioned regression rather than this simple proxy.

**Hydro zone-split confirmed:** gen_hydro_run_of_river classified ANTI_CORRELATED (r=−0.248). This matches the weather-driven hypothesis. The strong negative correlation is consistent with high hydro output occurring during rainy/high-flow periods when overall renewable generation suppresses prices. **Hydro RoR should remain in RENEWABLES_UNCENSORED for forecasting purposes** — it is genuinely uncensored (dispatched whenever water flows), just has lower absolute generation due to the 2018 AT zone split removing Austrian capacity.

**Implications for R1 (censoring):**
- Confirmed: hard_coal, lignite, fossil_gas are genuinely CENSORED. Do not forecast them directly; derive from merit-order intersection as residuals.
- Confirmed: wind_onshore, wind_offshore are the primary anti-correlated uncensored supplies — forecast these first, they drive the most price variance.
- Revised: waste is borderline-CENSORED (r=0.158). For safety, treat it as UNCENSORED in the forecasting pipeline (small contribution, avoid feedback loop).
- Nuclear: treat as structurally-zero post-2023-04-15. Ignore in forecasting pipeline.
- Oil: too sparse for reliable empirical bid price estimation. Use LCOE literature value (250 EUR/MWh) as a cap for the supply stack.

**Implications for iter 8 (supply stack calibration):**
The simple marginal-proxy bid price table is not suitable for supply-stack calibration. A better approach: for each plant type, regress observed price on dispatch indicator variables across the full post-2019 dataset using a time-conditioned model (e.g. quarterly cross-sections). The 2022 gas crisis distorts any single-window estimate. Iter 8 must explicitly control for time period.

### Iter 1 findings (2026-05-09)

**Column availability:** All 16 `gen_*` columns and all 16 `cap_*` columns are present. Only `cap_energy_storage` is 100% null (not in taxonomy). No missing columns.

**Key structural findings (2015 vs 2025 mean hourly MW):**
- **Nuclear:** 38,522 MW → 0 MW (−100%). Mean pre-cutoff: 30,123 MW; post-cutoff: 176 MW. Hard structural break at 2023-04-15. ✓ confirmed
- **Lignite:** 61,094 MW → 30,210 MW (−50.6%). Largest single contributor in 2015, now halved.
- **Hard coal:** 37,890 MW → 12,348 MW (−67.4%). Steepest relative decline among fossils.
- **Solar:** 16,262 MW → 41,128 MW (+153%) by 2025; capacity grew from ~40 GW to ~90 GW. 2024 mean was 28,891 MW (1.8x the 2015 level — the direction said "tripled" but absolute mean gen only ~1.8x because solar has low capacity factor; installed capacity genuinely tripled).
- **Wind onshore:** 34,785 MW → 43,264 MW (+24%). Modest growth despite capacity roughly doubling — utilisation rate likely flat/declining due to curtailment or calm periods.
- **Wind offshore:** 3,728 MW → 10,467 MW (+181%). Fastest-growing in absolute terms among established renewables.
- **Fossil gas:** 10,878 MW → 24,586 MW (+126%). Filling the gap left by nuclear + coal exit.
- **Hydro run-of-river:** 14,858 MW → 6,157 MW (−59%). Suspicious — likely data quality issue (capacity column may include Austrian RoR that left DE_LU zone after AT split).

**Utilisation rate anomalies:**
- Lignite and hard_coal show utilisation > 1.0 in early years (e.g. lignite: 2.887 in 2015). This strongly suggests the `cap_*` columns for early years understate installed capacity — likely because the DE_AT_LU zone was split and capacity data was not retroactively corrected. **Do not use raw utilisation rates before ~2019 for calibration.**
- Fossil gas utilisation rose from 0.30 to 0.68 — confirms gas became the marginal plant more often.
- Coal gas utilisation exploded (0.000 → 1.477) — likely small capacity base + reclassification artifact.

**Implications for R1 (censoring):**
All dispatchable fossils show utilisation rates < 1 (after accounting for the early-year data issue), confirming they are dispatched less than their available capacity — i.e., they ARE censored by demand. Renewables utilisation is weather-driven and not demand-constrained. The censoring hypothesis is confirmed at this descriptive level. Iter 2 should run the regression test to formally classify each plant.

**Implications for R2 (structural breaks):**
At minimum three structural breaks are visible:
1. Nuclear: hard break 2023-04-15.
2. Coal-phase (lignite + hard_coal): gradual decline from ~2016, acceleration post-2019.
3. Gas: step up in 2022 (energy crisis) — fossil_gas generation more than doubled between 2020 and 2022.
Rolling windows ≤ 365 days are mandatory for any generation forecaster.

**Hydro anomaly note:** `gen_hydro_run_of_river` and `gen_hydro_reservoir` show suspicious trends — they need further inspection in iter 2/3 to separate genuine decline from zone-split artifacts (AT left the DE_AT_LU bidding zone in 2018).

## Next Ideas

### After Iter 12 — Future ideas
- **Add import/export residual supply.** Scarcity is over-assigned because cross-border flows and flexible imports are missing from the stack.
- **Use weather/NWP.** Wind and solar errors are too large without real weather features.
- **Replace step stack with probabilistic residual-demand curve.** Learn `price | residual_demand, quarter, hour, scarcity_state` instead of hard plant-layer prices.
- **Model spike events directly.** Scarcity spikes need event-conditioned tail model, not random premium.
- **Fix stochastic dispatch benchmark.** Implement full-horizon non-anticipative stochastic MIP before trusting stochastic PnL.
- **Treat this direction as complete for now.** The causal pipeline is explainable, but current PnL is not competitive.

### After Iter 11
- **Iter 12 should run stochastic dispatch POC.** Use iter-11 scenarios, small scenario count, canonical folds.
- **Compare three dispatch inputs:** deterministic iter-9 primary point forecast, scenario mean/q50, and stochastic scenario set.
- **Keep runtime bounded.** If full stochastic MIP is slow, use greedy/heuristic stochastic dispatch first and document the limitation.
- **Report spike risk.** q90 only covers 60.5% of top-decile price hours, so final write-up must state that shortage spikes remain undercovered.
- **If tokens remain after iter 12, brainstorm future ideas.** Keep it compact.

### After Iter 10
- **Iter 11 should build joint price scenarios.** Add demand uncertainty, combine with renewable scenarios, then run each scenario through the merit-order stack.
- **Keep POC small:** 10 folds × 38h × 20 scenarios is enough. No XGBoost.
- **Use dependence, not independent sampling.** Start with shared scenario ranks or fold/block bootstrap so low-renewable/high-demand states co-occur.
- **Add scarcity price tails explicitly.** When residual demand/scarcity bucket is high, scenario prices need upside spikes. Median stack prices will miss them.
- **Solar needs better conditioning later.** For iter 11, carry solar POC with caveat; do not spend the whole iteration tuning solar quantiles.

### After Iter 9
- **Iter 10 starts Phase D: stochastic POC.** Do not tune deterministic point forecasts first.
- **Keep it cheap.** Estimate complexity before running. Preferred POC: residual/scarcity-conditioned scenarios around saved iter-7 component forecasts or iter-9 price residuals. Avoid full XGBoost quantile sweep unless the estimate is clearly acceptable.
- **Scenario target:** create high-price tails for scarcity/residual-demand states. Median price cannot represent shortage spikes.
- **Evaluate coverage and spike behavior first.** PnL can wait until iter 12 if scenario calibration is not yet coherent.
- **Use compact output.** Write details to result files; chat/final output should only report result, files, tests, next action.

### After Iter 8
- **Iter 9 should be an end-to-end deterministic causal pipeline with error decomposition.** Report at least three views: perfect-input price synthesis from iter 8, forecast-input price synthesis, and trading PnL from the resulting price forecast.
- **Use the post-nuclear-exit subset as the primary current-market readout.** Post-2019 remains useful for sample size, but 2019-2020 quarters are structurally different and dominate the worst synthesis WAPE.
- **Keep the synthesis diagnostics visible.** Save price traces, scatter plots, monthly WAPE, residual-by-hour, marginal-layer distribution, and residual-vs-residual-demand plots in iter 9.
- **Treat scarcity as a modeling bucket, not literal lost load.** The scarcity assignment is capturing missing imports/exports, storage behavior, flexible demand, and capacity-accounting limitations. Iter 9 should label it accordingly and avoid overinterpreting it as physical shortage.
- **Negative-price/renewable-surplus behavior needs a separate curve later.** A single quarterly renewable-surplus price gives very high WAPE. If iter 9 underperforms mainly in surplus hours, add a surplus-specific model before stochastic extension.
- **Do not stop after iter 9.** Regardless of deterministic PnL, continue to iter 10-12. The point/median pipeline cannot represent shortage-driven price spikes; stochastic scenarios are the reason to continue.
- **Prepare iter 10 with a small stochastic POC.** Before running XGBoost or large scenario loops, estimate model-count/runtime. If expensive, start with residual bootstrap, RF empirical residuals, or scarcity-conditioned synthetic spike scenarios.
- **Use short handoff text.** Next agents should write compact results and put detail in result files. No long chat summaries.

### After Iter 7
- **Iter 8 should now build the empirical supply stack and price curve.** Use the selected per-target forecasters from iter 7 as the forecast inputs, but first validate the price synthesis with actual historical supply/demand so we know the merit-order curve's own error floor.
- **Solar enters the stack as MW, not utilisation.** Train/forecast utilisation with RF because that target is well behaved, then convert to `gen_solar` MW using `cap_solar` at each forecast timestamp. Keep both utilisation and MW diagnostics in every future solar run.
- **Demand enters the stack as MW after RF relative-demand scaling.** Forecast `demand_relative`, multiply by the rolling demand level, and plot the resulting MW forecast-vs-actual because the supply intersection consumes absolute demand.
- **Wind onshore remains Ridge for iter 8.** RF did not improve the absolute MW forecast and increased fold variance.
- **Wind offshore needs a sensitivity branch.** RF technically won mean WAPE by 1.11 points, but the gain is too small and variance worsened. Run the supply-stack validation with both offshore choices or at least record the chosen offshore model explicitly in the results.
- **Hydro RoR and small renewables should be rolling-mean supply layers.** Their cap-normalised targets were artifacts. Treat them as slow-moving uncensored supply until better external capacity/weather inputs exist.

### After Iter 5
- **Solar should be included in iter 7 as a control arm.** Ridge remains the default because the
  target and cap column are valid and the error source is mostly cloud variability, but RF should
  be tested on the same `gen_solar / cap_solar` target to avoid assuming Ridge is optimal. The
  experiment must also emit and plot total solar MW forecasts, because the supply stack consumes MW
  rather than utilisation.
- **Cap column unreliability changes the forecasting strategy.** Only solar has a valid cap column. All other renewable targets should use absolute MW generation, not utilisation rate. The supply-stack in iter 8 must also use raw MW forecasts rather than cap-normalised utilisation rates.
- **Wind onshore and offshore need RandomForestForecaster in iter 7.** They show non-linear intraday bias structure that Ridge cannot capture. Both also benefit from absolute MW target (avoids cap-clipping artifact).
- **Hydro RoR and small renewables should be treated as slow-moving constants.** Their actual generation is nearly constant (~6,000–7,000 MW for hydro, ~21,000 MW for small renewables aggregate). A simple 7-day rolling mean of absolute MW is sufficient for the supply stack. No forecasting model required for these targets.
- **Iter 6 (demand forecast) is unaffected by the cap issue.** Demand has no capacity ceiling and is already modelled in absolute units. Proceed as specified.
- **Wind WAPE meaningful range is ~40–45% (excluding synoptic spikes).** Folds with WAPE 150%+ are isolated storm/calm events. The median fold WAPE is ~42%, comparable to solar. Wind is not harder to forecast than solar at this timescale without NWP.

### After Iter 4
- **Iter 5 wind feature set is fully specified.** Replace lag-24h with lag-48h and lag-72h for wind onshore and offshore. Use rolling-72h mean for offshore (front persistence). Add cyclic month for offshore (North Sea seasonal pattern). Expect WAPE ~25–40% for wind_onshore (stronger temporal autocorrelation than solar).
- **Aggregate small renewables:** Combine biomass + waste + other_renewable + geothermal into `gen_small_renewables` target before fitting. These sources are individually noisy but collectively more stable. Use lag-168 + lag-24 + rolling-7d mean (no cyclic hour needed, as they lack intraday pattern).
- **Hydro RoR:** Consider whether to include hydro_run_of_river at all. It shows strong anti-correlation with price (iter 2, r=−0.248) and zone-split artifact (−59% drop in iter 1). Post-2019 data should be cleaner, but capacity column may still be unreliable. Verify by checking if `cap_hydro_run_of_river` is stable post-2019.
- **Rolling window constraint:** Wind forecasts should respect ≤ 365-day training windows (synoptic patterns shift with climate). Consider adding `max_train_rows` parameter to `ForecastValidator` or pre-filtering the training data in the experiment script.

### After Iter 3
- **Iter 4 feature set is now fully specified.** Implement `RidgeForecaster` with: sin/cos hour, sin/cos day-of-year, lag-24h, lag-168h, rolling-7d mean of utilisation rate. Test on gen_solar / cap_solar. Expect WAPE around 30–40% (solar is hard without NWP; this is the baseline to beat with ML in iter 7).
- **Wind features confirmed:** for iter 5, use lag-48h and lag-72h as primary lags instead of lag-24h. Use rolling-72h mean for offshore. Add cyclic month for offshore.
- **Rolling window constraint hardened:** solar IQR trend +6,211 MW/year means a 2-year training window captures ~3x the variance of a 1-year window. Use ≤ 365 days in ForecastValidator — this is now empirically justified, not just precautionary.
- **Gas intraday profile useful for iter 8 supply-stack calibration:** fossil gas peaks at 17:00 UTC (evening ramp), minimum overnight. The supply stack should reflect this: gas capacity is structurally available but its dispatch follows residual load.

### After Iter 2
- **Iter 3 priority: wind_onshore and solar generation profiles.** Wind_onshore is the strongest anti-correlated plant (r=−0.268); its profile statistics are most important for the downstream generation forecaster. Solar shows seasonal patterns that will drive the iter 4 utilisation-rate forecaster. Focus heatmaps on these two + wind_offshore for maximum signal.
- **Iter 3: seasonal variability of fossil gas.** Fossil gas is now the primary marginal plant (CENSORED, r=0.180, 126% growth). Its generation profile statistics (spread by hour-of-day, week-of-year) will characterise when the merit order is "tight" vs. "loose" — important for iter 8 supply-stack calibration.
- **Flag for iter 8:** The simple marginal-proxy bid price approach is not suitable. Use time-conditioned regression (quarterly cross-sections) to separate plant-type bid prices from the 2022 gas-crisis period. The iter 2 empirical bid price table should NOT be used directly as calibration input — document this explicitly before iter 8 begins.
- **Flag for taxonomy:** gen_waste (r=0.158, borderline CENSORED) should be treated as UNCENSORED in the forecasting pipeline to avoid feedback loops. Document this override in `plant_taxonomy.py` as a comment.

### After Iter 1
- **Iter 2 priority: hydro zone-split artifact.** The large decline in `gen_hydro_run_of_river` (−59%) is almost certainly the 2018 Austria exit from DE_AT_LU zone, not a genuine decline. Iter 2's censoring regression will reveal whether its correlation with price is positive (censored/dispatchable) or near-zero (weather-driven but structurally broken by zone split). If the latter, hydro RoR may need to be excluded from the renewable forecast targets — or handled with a post-2019 data filter only.
- The utilisation > 1.0 anomaly for lignite/hard_coal before ~2019 means we should use a `year >= 2019` filter for calibrating the merit-order curve — the early capacity data is unreliable.
- Fossil gas is now clearly the most interesting marginal plant (utilisation rising, most correlated with price). Iter 2 should confirm it is censored (positive price correlation) and compute its empirical bid-price distribution.
