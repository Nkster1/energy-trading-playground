# Merit-Order Pipeline: Final Critique After 12 Iterations

**Date:** 2026-05-10
**Scope:** 12-iteration causal merit-order direction (2026-05-09). Performance reference: locked baseline 85.76%, current best 90.76%, perfect upper bound 100% = 3,210.39 EUR.
**Final causal pipeline result:** 21.39% PnL capture (−64.37 points vs locked baseline).

---

## 1. Which causal decomposition parts are still defensible?

**The censored vs uncensored generation classification is correct and empirically confirmed.** Iter 2 verified that dispatchable fossils (hard_coal r=0.592, lignite r=0.495, fossil_gas r=0.180) are positively correlated with price, confirming censoring, while renewables (wind_onshore r=−0.268, solar r=−0.135) are anti-correlated or neutral. This is not an artefact — it accurately reflects the market structure where renewables bid at zero and are dispatched before fossils.

**The insight that cap columns are unreliable for wind and hydro is valuable and durable.** Iter 5 found generation-to-capacity ratios exceeding 1.0 for 32% of wind_onshore hours and 60% of wind_offshore hours. Any ML model that naively uses utilisation rates for these columns will train on corrupted targets. This finding would hurt any direct price-forecasting model that added these features, not just the causal pipeline.

**The supply-stack layer assignment is structurally correct.** Gas as the most common marginal plant (20,863 hours), with hard coal below and scarcity above, matches European electricity market theory and available evidence from price levels. Even though price synthesis error is large (WAPE 29.94% with perfect inputs), the layer assignments are directionally correct: the 18.83% WAPE for fossil gas hours confirms the model knows what the marginal plant is most of the time.

**The demand forecasting result (RF WAPE 2.96% on demand_relative) is excellent and reusable.** Demand is the most predictable component of the pipeline and the RF model captures the non-linear evening ramp and overnight floor that Ridge misses. This forecast quality is competitive with commercial demand forecasting and would improve any direct price model that uses demand as a covariate.

**The import/export residual finding (Task 001) is well-established.** Pearson r = −0.219 between merit-order residual and import volumes confirms that missing cross-border flow is a genuine structural gap in the current model, not a random noise source.

---

## 2. Which assumptions failed empirically?

**The core pipeline assumption — that renewable point forecasts and a step-function supply stack are sufficient for price synthesis — failed badly.** With actual forecast-quality inputs, price WAPE is 54.18% vs the locked XGBoost baseline at ~24%. Even with perfect (oracle) supply and demand inputs, WAPE is 27.49%. The synthesis layer has an irreducible error floor that is already larger than the XGBoost forecast error.

**The utilisation-rate normalisation assumption failed for wind and hydro.** The cap columns for wind_onshore, wind_offshore, and all hydro types are severely underreported in the ENTSO-E data, making utilisation rates meaningless. This was not anticipated in the original direction (which prescribed capacity normalisation for all renewables) and required a mid-stream design change in iter 5 to absolute MW targets.

**The step-function merit-order is too coarse to recover prices in high-price regimes.** Scarcity remains the second-largest assigned layer (14,676 hours post-iter-8), even after adding hydro reservoir and pumped hydro to the flexible layer and using `max(cap, actual_gen)` for dispatchable availability. This indicates that the step-function with five layers (renewables, lignite, coal, gas, scarcity) is missing continuous intraday price variation within each layer — the real market has within-plant bid heterogeneity, import/export, and storage dynamics that a lumped-cost step function cannot represent.

**The stochastic greedy extension assumption failed completely.** The hypothesis that stochastic scenario generation would improve PnL over the deterministic point forecast was not borne out. All four stochastic greedy variants underperformed the deterministic baseline: scenario_q50 achieved only 4.38% vs 21.39%. The scenario generator was too biased and conservative, missing spike hours (top-decile spike coverage only 60.5% even at q90).

---

## 3. Which errors are missing features vs wrong modelling layer?

**The residual-demand-to-price curve is wrong in principle at the current coarseness level, but the idea is salvageable with a different implementation.** Task 002 showed that a simple binned quantile curve on residual demand achieves WAPE 26.0% with actual inputs vs 27.5% for the full supply stack — equivalent performance with far less infrastructure. This suggests the supply stack's step-function is not adding value over a direct empirical residual-demand curve. The right approach is to use the curve directly (possibly with fuel-price as a second axis to handle CO2 and gas price variation) rather than explicitly building and pricing each plant layer.

**The wind and solar forecast errors are primarily missing covariates, not structural.** Onshore wind WAPE of 84.25% (Ridge) and the synoptic event spikes (single folds at 150%+ WAPE) are characteristic of models without numerical weather prediction (NWP) input. Solar WAPE fell dramatically from Ridge 58.49% to RF 32.28% when the non-linear day/night envelope was captured — this is a model structure improvement, not a missing feature. For wind, the lag/rolling features simply cannot capture synoptic-scale weather patterns; NWP is necessary, not optional.

**The scarcity over-assignment is a missing features problem.** If net import/export (Task 001: r = −0.219 with residuals), gas TTF spot price, and planned outage notifications were added as features to the supply stack, many scarcity-assigned hours would be correctly reclassified. The structural assumption (Germany is isolated from European interconnectors) is wrong; fixing it requires data, not a new model architecture.

---

## 4. Where did stochasticity help?

**Stochasticity did not help in any completed experiment.** The 12-iteration direction produced no case where a stochastic variant exceeded its deterministic counterpart.

- Iter 12: all four stochastic greedy strategies underperformed the deterministic_primary strategy. The q90-aggressive scenario, which should capture upside price spikes, captured only 8.53% vs 21.39% for the deterministic approach.
- The stochastic_program direction (3-fold backtest, separate direction) showed two-stage MIP underperforming deterministic MIP by −9.3% (−69.5 EUR/fold).
- The uncertainty_modelling direction showed stochastic 3-scenario MIP underperforming deterministic MIP by −81 vs −100% uplift over greedy (MIP-stochastic: +81%, MIP-deterministic: +100%).

**Task 003's mean-price equivalence finding is the decisive theoretical result.** When dispatch decisions are fully non-anticipative (a single shared schedule, as in day-ahead energy markets), the stochastic objective `(1/S) * sum_s sum_h price[s,h] * (d[h] - c[h])` is algebraically identical to optimising on mean prices. The prior claim in the stochastic_program direction that non-anticipativity "implicitly penalises charging in high-downside-risk hours more than mean price would suggest" is incorrect for linear PnL. This is not a modelling weakness — it is a mathematical identity. The only way to break the equivalence is to introduce a non-linear risk measure (CVaR) in the objective.

The practical implication: given that the causal pipeline's stochastic scenarios are biased and that the mathematical framework collapses to mean-price anyway, the stochastic extension of the causal pipeline in its current form has no theoretical or empirical value. Stochasticity only has value if: (a) the scenario generator is well-calibrated for the tails, and (b) the objective is non-linear (CVaR or similar). Neither condition holds here.

---

## 5. What would justify continuing vs stopping?

**The threshold experiment that would justify continuing the causal direction:**

A residual-demand curve (Task 002 architecture: `QuarterConditionedResidualPriceCurve`) with net import, gas TTF, and CO2 price as additional conditioning variables, evaluated end-to-end on the 10-fold canonical protocol using the RF demand and RF solar forecasts from iter 7, must achieve price WAPE below 35% and PnL capture above 65%. At 35% WAPE the gap to the XGBoost baseline (24%) is still large, but at 65% PnL capture the causal pipeline would at least recover more than random. The current 21.39% is below seasonal naive (74.25%), which is the absolute floor for a useful model.

**The specific experiments that would constitute meaningful progress:**

1. Add net import as a feature in the price synthesis step and re-evaluate the perfect-input WAPE. If perfect-input WAPE drops from 27.5% to below 20%, the import/export gap is the main residual and worth addressing.
2. Replace the five-layer step stack with the residual-demand binned curve (Task 002). If forecast-input WAPE drops from 54% to below 40%, the simplification is correct and the step stack should be abandoned.
3. Add gas TTF (fuel-price covariate) to the curve and re-evaluate. If Q1/Q4 WAPE drops significantly relative to Q2/Q3 (gas dominates winter pricing), the time-varying price level is a major recoverable error source.

**The stopping criterion:**

If, after adding net import and replacing the step stack with the residual-demand curve, end-to-end PnL capture on the 10-fold canonical protocol is still below 70% (−15.76 points vs locked baseline), the causal approach is structurally insufficient and the research direction should pivot. The XGBoost + residual_load feature already achieves 90.76% with a week of feature engineering. Causal structure cannot be justified on PnL grounds if it cannot close at least half the gap to 90.76%.

**The more productive alternative:**

The highest-value next step identified across all 12 iterations and 3 supporting tasks is adding NWP wind forecasts as covariates to the XGBoost direct price model. Wind forecast error (WAPE 80%+) is the largest component source of causal pipeline error, but wind is also the largest covariate the XGBoost model currently uses only as a lag. NWP would improve both approaches. Implementing this in the direct XGBoost model is far simpler, can be evaluated in one iteration, and starts from a 90.76% base rather than a 21.39% base.

---

## Summary Recommendation

The causal merit-order pipeline completed all 12 prescribed iterations with intellectual integrity. The structural insights (censored/uncensored classification, demand forecastability, import/export as a residual driver) are correct and reusable. The empirical failure is also clear and honest: at 21.39% PnL capture vs 85.76% locked baseline, the pipeline is currently not competitive.

The direction should be deprioritised but not abandoned. The two-step fix — replace the supply stack with the Task 002 residual-demand curve and add net import as a conditioning variable — requires approximately two more iterations and would produce a definitive verdict on whether the causal framing can reach competitive performance. If those two iterations fail to exceed 70% PnL capture, the direction should be formally closed and resources redirected to NWP-enhanced direct price forecasting.
