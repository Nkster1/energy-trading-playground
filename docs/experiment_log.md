# Experiment log, May 2026

Every PnL and capture figure in this log came from the old evaluation, which had three dispatch
bugs and a 38-hour fold design (see the 2026-12-05 entry in `autoresearch/RESEARCH_LOG.md`). Read
it as a record of what was tried. Current results are in [benchmark.md](benchmark.md) and the
status of each direction is in [findings.md](findings.md).

A battery earns money by buying cheap electricity and selling it dear. The better the forecast of when prices will be high and low, the better the dispatch decisions — and the more money the battery makes. This log traces the research directions taken to improve that forecast and that dispatch, from the initial failure of XGBoost through to a causal merit-order model grounded in physics.

---

## Summary: all directions at a glance

| Direction | Final result | Status |
|---|---|---|
| Locked baseline (XGBoost + residual_load lag-168) | **90.76% PnL capture** (2,913.91 EUR/fold) | Current best |
| Direct XGBoost ablation (Sep 2025) | 96.0% of SeasonalNaive (−51 EUR) | Complete |
| MIP vs greedy dispatch | MIP doubles greedy PnL (+100%) | Complete |
| Causal merit-order pipeline | 21.39% PnL capture | Complete |
| NWP + residual-demand curve fixes | Solar WAPE 53.9% → 37.5%; ongoing | **Ongoing** |

The perfect-forecast upper bound is **3,210.39 EUR/fold**; the locked baseline is **2,764.56 EUR/fold** (85.76%).

![Model comparison across ablation variants](figures/backtest_sep_29/model_metric_comparison.png)

---

## 1. Baseline: why XGBoost initially failed [Sep 2025]

**The idea:** train an XGBoost model on historical DE/LU electricity prices to predict day-ahead prices, then use those predictions to decide when a 2 MWh / 1 MW battery should charge and discharge.

The first run was a disaster. The mean Spearman rank correlation between predicted and actual prices was **−0.47** — the model was actively inverting the within-day price ordering, charging when prices were high and discharging when they were low. Despite a seemingly reasonable WAPE of 57.7%, it destroyed 8,434 EUR relative to SeasonalNaive (which simply repeats last week's prices).

Three root causes were found:

**Root cause 1 — lag misalignment.** XGBoost was trained with lags [1, 2, 3, 24, 168]. In MLForecast's Direct Multi-Step (DMS) strategy — where one model is trained per forecast horizon — all lags are anchored to the forecast *origin*, not the target timestamp. To capture "same hour yesterday" at horizon h, you need lag (24 − h), not lag 24. With the original lag set, only horizons 21–23 had a feature pointing to the previous day's same-hour price. All others were learning from misaligned features.

**Root cause 2 — data starvation.** DMS trains 24 separate models. With a 90-day training window and a 7-day lag burn-in, each model had ~83 usable samples — far too few for a model with `max_depth=4` and 50 trees.

**Root cause 3 — raw integer hour encoding.** Trees split on thresholds and cannot learn that hour 23 and hour 0 are adjacent. Using raw integers for hour-of-day made the daily cycle invisible.

### Fixes and ablation results

| Fix | Change |
|---|---|
| Dense lag coverage | lags = {1…24} ∪ {48, 72, 96, 120, 144, 168, 192} |
| Cyclic time encoding | sin/cos(hour), sin/cos(day-of-week) |
| Stronger regularisation | max_depth 4→3, n_estimators 50→300, reg_lambda=5.0 |
| Larger training window | 90 days → 365 days |

With these fixes, the loss-function ablation showed:

| Model | MIP PnL (EUR) | vs SeasonalNaive | WAPE | Amplitude ratio (σ̂/σ*) |
|---|---|---|---|---|
| SeasonalNaive (baseline) | 6,859 | — | 36.1% | 1.069 |
| XGB-combined (quantile + tail weighting) | **6,807** | **−51** | 31.8% | 0.826 |
| XGB-mse | 6,790 | −69 | 23.3% | 0.897 |
| XGB-mad (L1 loss) | 6,613 | −246 | 22.9% | 0.773 |

**Key insight:** WAPE 23% but −69 EUR vs naive. The culprit is *amplitude compression*: MSE pushes predictions toward the conditional mean, narrowing the gap between predicted cheap and expensive hours. The optimizer then dispatches less aggressively. SeasonalNaive accidentally preserves amplitude by repeating last week's actual prices.

L1 loss (XGB-mad) makes compression *worse* — robustness to outliers is the opposite of what this task needs. Price spikes are the signal, not noise. The combined variant (quantile τ=0.80 + tail upweighting α=3) is the best at 6,807 EUR.

![Cumulative PnL across ablation variants](figures/backtest_sep_29/cumulative_pnl.png)

---

## 2. Physical covariates: residual load [4 iterations]

**The idea:** electricity prices in Europe are driven by supply-demand balance. When solar and wind are high and demand is low, prices fall. Adding a feature that captures this balance should help the model predict price levels more accurately.

The **residual load** is defined as:

$$rd_t = \text{demand}_t - \text{solar}_t - \text{wind}_t$$

Because the actual future residual load is not known at forecast time, the feature used is the value from the same hour one week ago: $rd_{t-168}$.

**Result: this single feature lifted PnL capture from 85.14% to 90.76%** — the current best direct-price model. Further iterations (adding more lag terms, rolling averages, interaction features) showed diminishing returns: **+0.62% marginal gain** from the entire follow-on feature engineering effort.

The ceiling is real. XGBoost on price is a black-box regressor — it learns correlations from the training window, but cannot extrapolate to novel supply/demand regimes. The ceiling is whatever the training data's price distribution allows the model to interpolate.

---

## 3. Smarter dispatch: MIP vs greedy [4 iterations]

**The idea:** the *same* forecast can be turned into much better decisions if you use a proper optimizer instead of a greedy threshold strategy.

Two dispatch strategies were compared on the same XGBoost forecast:
- **Greedy:** charge in the cheapest 33% of hours, discharge in the most expensive 33%.
- **MIP:** solve a Mixed-Integer Linear Program (MILP) that maximises expected revenue subject to battery physics constraints (SOC balance, power limits, efficiency, mutual exclusion of charge/discharge).

**MIP on the same forecast doubles greedy PnL (+100%, +385 EUR/fold).** The MIP finds globally optimal charge/discharge schedules that the greedy threshold strategy cannot — for example, it can delay charging to a slightly more expensive hour if that allows discharging during a bigger spike later.

**Stochastic scenarios didn't help — in the greedy strategy.** Generating multiple quantile price scenarios and feeding them to a greedy heuristic underperformed the deterministic MIP. A proper non-anticipative stochastic MIP is needed to exploit scenario diversity. This was proven formally: for linear PnL objectives, full non-anticipativity (where all scenarios share the same first-stage decisions) is *exactly equivalent* to solving on the mean price. Scenario diversity only adds value when combined with a CVaR (tail-risk) objective.

![MIP vs greedy dispatch comparison](figures/experiments/uncertainty_modelling_iter4.png)

---

## 4. Causal merit-order pipeline [12 iterations]

**The idea:** instead of forecasting prices directly, forecast the physical inputs that *determine* prices — renewable generation and demand — then synthesise price via the empirical merit-order curve.

In European electricity markets, the day-ahead price is set by the marginal cost of the last plant dispatched to meet demand. The supply stack is ordered by marginal cost (renewables ≈ 0, lignite, coal, gas, oil). High renewable generation lowers residual demand; a lower residual demand means cheaper marginal plants set the price.

$$\text{price} = f(\underbrace{\text{demand} - \text{solar} - \text{wind} - \text{other renewables} - \text{net import}}_{\text{residual demand}})$$

The appeal is explainability and extensibility: if you understand the mechanism, you can run sensitivity analyses, model individual supply shocks, and extend the model as market structure changes.

### What was built (12 iterations in 4 phases)

**Phase A — data analysis:** Identified which generation columns are "censored" (dispatchable plants only run when demand requires them — their generation is not a free signal) vs uncensored (renewables run whenever wind blows or sun shines). Validated that the wind capacity columns are unreliable pre-2019 and should not be used as denominators.

**Phase B — component forecasters:** Built ridge regression and random forest forecasters for demand, solar, and wind generation. Demand forecasts achieved **2.96% WAPE** — excellent. Solar and wind are harder (weather-driven). Wind forecast WAPE ranged 58–81% using only temporal features, and a key data quality problem was found: wind capacity columns are so under-reported that 59.7% of offshore wind hours have generation exceeding reported capacity. Absolute MW is the only valid target.

**Phase C — price synthesis:** Fitted an empirical supply stack from historical marginal costs. Even with perfect renewable inputs, the supply stack achieves **27.49% WAPE** on price — an irreducible floor set by factors the stack cannot represent (imports, hydro decisions, reserve requirements, CO2 price variation).

**Phase D — end-to-end:** Combined all components: wind/solar/demand forecasts → residual demand → supply stack → price → battery dispatch.

### Results

| Component | WAPE |
|---|---|
| Demand forecast | 2.96% |
| Solar forecast (temporal features only) | 34.2% |
| Wind forecast (temporal features only) | 58–81% |
| Price synthesis (perfect renewable inputs) | 27.49% |
| **End-to-end PnL capture** | **21.39%** |

The end-to-end result of 21.39% PnL capture falls far below the 85.76% locked baseline. Two bottlenecks compound: (1) renewable forecast error propagates into residual demand error; (2) price synthesis has a floor even with perfect inputs. The causal pipeline's value is explainability and extensibility, not raw performance — this motivated the next direction.

![Supply stack price scatter — 27.49% WAPE even with perfect residual demand](figures/experiments/merit_order_iter08_price_scatter.png)

![Quarterly marginal cost curves from the empirical supply stack](figures/experiments/merit_order_iter08_quarterly_costs.png)

![End-to-end causal pipeline — 21.39% PnL capture](figures/experiments/merit_order_iter09_pnl_capture.png)

![Price trace: model vs actual for median fold](figures/experiments/merit_order_iter09_price_trace.png)

![Stochastic dispatch strategy comparison across folds](figures/experiments/merit_order_iter12_strategy_pnl.png)

---

## 5. Fixing the causal pipeline: NWP + residual-demand curve [ongoing]

**The idea:** address the two identified bottlenecks with targeted fixes.

Two bottlenecks were identified in the causal pipeline:
- (a) Wind/solar forecast error (wind WAPE 69–81%, solar WAPE 43%)
- (b) Supply stack synthesis error floor (27.49% WAPE even with perfect inputs)

Three fixes are being developed in the `nwp_causal_pipeline` research direction:

### Fix 1: ERA5 weather data (NWP features)

Open-Meteo Historical Archive provides ERA5-based reanalysis data at hourly resolution for any location, free. Six variables were fetched for the DE/LU centroid (51°N, 10°E) and North Sea offshore point (55°N, 8°E) for 2019–2025: cloud cover, direct radiation, diffuse radiation, wind speed at 100m, wind direction, surface pressure. All NaN fractions were 0%.

**Important constraint:** to avoid look-ahead leakage, all NWP features are lagged by 24 hours (suffix `_da`) — the model only sees what was *forecasted* the previous day, not the actual weather at the hour being predicted.

Solar forecast results:
- Ridge (base, no NWP): **53.88%** WAPE
- Ridge + NWP (cloud cover, radiation): **41.84%** WAPE (−12.0 pp)
- Random Forest + NWP: **37.47%** WAPE (−16.4 pp)

The cloud cover × hour-of-day interaction is nonlinear (RF captures it via splits; Ridge needs explicit interaction terms). Both NWP models beat the 5 pp improvement threshold on every fold.

![Wind offshore capacity vs generation — 59.7% of hours have gen > reported cap](figures/experiments/nwp_wind_cap_offshore.png)

![Wind onshore capacity audit — 32.2% clip fraction, median ratio 0.65](figures/experiments/nwp_wind_cap_onshore.png)

### Fix 2: residual-demand curve replaces supply stack

Instead of a physics-based supply stack (which requires accurate marginal cost data per plant), an empirical curve is fitted directly from historical data: bin residual demand into 20 equal-frequency buckets, fit median and p80 price per bucket, condition on calendar quarter (Q1–Q4) to capture seasonal merit-order shifts (gas prices, CO2 prices).

The **QuarterConditionedResidualPriceCurve** achieves **26.0% WAPE** — matching the supply stack's 27.49% at a fraction of the complexity, with no marginal-cost data required.

![Residual demand vs price scatter with fitted median and p80 curves](figures/experiments/residual_price_curve_scatter.png)

![PnL comparison: residual-demand curve vs supply stack](figures/experiments/residual_price_curve_pnl.png)

### Fix 3: CVaR dispatch (designed, not yet fully evaluated)

The stochastic MIP theorem proved: with a linear PnL objective, sharing decisions across scenarios is equivalent to optimising on mean price. CVaR (`max E[PnL] - λ·CVaR_α(PnL)`, λ ∈ [0.1, 0.2], α = 0.9) breaks this equivalence by penalising bad outcomes in the worst-α fraction of scenarios. This is where stochastic scenarios should add genuine value.

### What's next

- **Wind NWP forecasting** (iter 3): apply Random Forest + cubic wind speed features to onshore and offshore targets; report causal pipeline PnL with NWP inputs
- **XGBoost + NWP injection** (iter 6): add cloud cover, radiation, and wind speed as day-ahead covariates directly into the XGBoost direct-price model — the most promising near-term path to beating 90.76%
- **Import conditioning** (iter 4): condition the residual-demand curve on net import level (r = −0.219 correlation found between imports and merit-order residuals)
- **CVaR dispatch evaluation** (iter 5): ablate λ ∈ {0.1, 0.2} vs deterministic MIP

Technical direction file: `autoresearch/directions/nwp_causal_pipeline.md`
