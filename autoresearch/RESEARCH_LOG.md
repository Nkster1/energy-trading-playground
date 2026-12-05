# Research Log

One entry per completed evaluate phase. Most recent first.

Format: `## YYYY-MM-DD | <direction> | <outcome> | PnL delta vs baseline`

---

## 2026-12-05 | evaluation | Three evaluation bugs fixed; new canonical benchmark (v2) | earlier capture figures are not comparable

An audit of the evaluation code found three bugs. Every PnL figure in the entries below was produced with at least one of them.

1. `BatteryOptimizer`, `NonAnticipatativeStochasticOptimizer` and `CVaRBatteryOptimizer` only applied the SOC balance for hours 0..H-2, so the last hour's charge and discharge never touched the state of charge. The optimizer could sell up to 1 MWh it never stored in the last hour of every fold. With flat 50 EUR prices and an empty battery it reported 50 EUR profit. Folds also started half full with no terminal condition, so the starting energy was sold as profit (97 EUR on the same flat prices).
2. `simulated_trading_pnl` and `greedy_pnl` charged in the cheapest hours and discharged in the most expensive ones regardless of time order, and applied the round-trip efficiency on both legs. On the 10 canonical folds, 4 contained a sale before the purchase that funded it. The perfect-forecast total of 3,210.39 EUR is reproduced exactly by the old code; the corrected greedy gives 3,246.47 EUR.
3. `CVaRBatteryOptimizer` combined the PnL form of the CVaR constraint with the loss form of the objective, so ζ ran to its -1e9 bound and the objective became about λ·1e9. The PnL term then sat below the MIP gap and the solver returned a do-nothing schedule (expected PnL 0 on a synthetic test for every λ > 0). The conclusion of the spike_prediction_cvar direction ("CVaR over-hedges because of false positives") is therefore not supported; CVaR dispatch was never actually tested.

Fixes: the SOC balance now covers every hour with an end-of-horizon SOC variable, and the end SOC must be at least the start SOC (`energy_neutral=True`, default). Greedy executes trades in time order with per-leg efficiency and skips charge hours after the last discharge hour. The CVaR objective now adds λ·CVaR(PnL); on synthetic scenarios a larger λ lowers expected PnL and raises worst-10% PnL as it should. `tests/test_dispatch_physics.py` covers all three with closed-form cases.

The old protocol also scored a 38-hour window starting 10:00 UTC on D-1, so 12 or 13 of the 38 hours (the rest of local day D-1) had already cleared in the previous auction, and it used 10 folds. The new canonical benchmark (`make benchmark`, `src/energy_trading/evaluation/day_ahead_backtest.py`) scores one Europe/Berlin delivery day per fold over 12 months, dispatches with the MILP and reports capture with bootstrap intervals. Results: see the "Evaluation baseline v2" table in `autoresearch.md`.

## 2026-05-10 | spike_prediction_cvar | Follow-up p95 threshold: FPR=15.78%, coverage=100.0%, CVaR best=44.38% PnL capture vs p90 CVaR best 44.11% | pnl_capture: 44.38%

Tightened threshold from p90 to p95 to reduce FPR (root cause of CVaR over-hedging in iter 3). 10-fold walk-forward, 4 variants (Stoch λ=0, CVaR λ=0.05, λ=0.1, λ=0.2). FPR dropped from 21.0% to 15.78% (−5.2 pp) but did NOT reach target <10%. Coverage improved from 91.7% to 100.0% (only 2 folds have p95-defined spikes, both covered). Best CVaR (λ=0.05): 44.38% capture vs p90 best 44.11% (+0.27 pp — marginal). p95 Stoch λ=0: 42.59% vs p90 Stoch λ=0: 53.32% (−10.7 pp — p95 threshold hurts the non-CVaR baseline). λ sensitivity: fold 5 again the outlier (λ=0: -1.0%, λ=0.05: 7.58%). Conclusion: p95 threshold adjustment alone is insufficient — FPR needs to drop to <10% for CVaR to consistently add value; threshold tuning gives diminishing returns. All variants far below locked baseline (85.76%) and current best (90.76%) because lag-38 proxy input is too weak. Results: `experiments/results/spike_followup_p95_threshold/20260510_144026/`. Tests: 268 passed (no new tests needed).

## 2026-05-10 | spike_prediction_cvar | Iteration 3 FINAL: CVaR dispatch ablation — Stoch(λ=0) 53.32% capture (1711.76 EUR), CVaR(λ=0.1) 44.11% (1416.25 EUR), CVaR(λ=0.2) 44.11% — CVaR dispatch does NOT improve over mean-price stochastic MIP; non-anticipativity deviation 0.000 EUR confirmed; lag-38 proxy used (XGB failed on data gaps) | pnl_capture: 44.11% (best CVaR)

8-fold walk-forward (10 folds, all valid). 5-variant ablation: Greedy(lag-38 proxy)=-26.24%, MIP_det(lag-38)=14.51%, Stoch(λ=0)=53.32%, CVaR(λ=0.1)=44.11%, CVaR(λ=0.2)=44.11%. Non-anticipativity check: max |mean-scenario MIP - stochastic MIP| = 0.0000 EUR — theorem holds perfectly. λ sweep shows λ>0 hurts on 2 of 3 test folds and helps on 1 (fold 5: λ=0 gives 17.96 EUR, λ=0.05 gives 243.24 EUR — one outlier fold). CVaR(λ=0.1) PnL < Stoch(λ=0) PnL on 8/10 folds — stop condition triggered. The CVaR penalty causes the optimizer to hold battery capacity in reserve during predicted spike hours, but the false-positive rate (21%) means this over-hedging costs more PnL than the spike capture gains. All variants far below locked baseline 85.76% (lag-38 proxy is a weaker input than XGB+residload which achieves 90.76%). MLForecastXGBoostWithResidualLoad failed on all folds (missing/duplicate timestamps at 2023-01-31 UTC in market data). Tests: 270 passed (10 new). Results: `experiments/results/spike_iter03_cvar_dispatch/20260510_142803/`.

## 2026-05-10 | spike_prediction_cvar | Iteration 2: scenario generator — spike coverage 91.7% (target >60%), FPR 21.0% (target <25%), isotonic calibration improved Brier 0.127→0.051, equivalence theorem confirmed, CVaR gap E[PnL]=661 vs CVaR(0.9)=12 EUR confirms fat tail signal; stop condition NOT triggered | pnl_capture: no_result

8-fold walk-forward (8 valid folds with spikes, 2 folds had 0 spikes in test window). SpikeScenarioGenerator: isotonic-calibrated XGBoost + QuarterConditionedResidualPriceCurve base prices + Bernoulli+persistence (γ=1.5) + per-quarter empirical spike CDF. 20 scenarios per fold. Coverage: 7/8 folds had 100% coverage; fold 4 had 33% (high-threshold fold, θ=150 EUR/MWh, low classifier p_hat). Calibration: isotonic improved Brier by +0.0766 (0.1273→0.0507). Dispatch test: Det MIP = Stoch(λ=0) within 1e-5 EUR — theorem confirmed. CVaR(0.9)=12 EUR vs E[PnL]=661 EUR — large tail gap that CVaR optimizer can exploit. FPR elevated in low-threshold folds (30-40%); iter 3 λ sweep needed. Results: `experiments/results/spike_iter02_scenario_generator/20260510_141441/`. Tests: 260 passed (20 new).

## 2026-05-10 | spike_prediction_cvar | Iteration 3 FINAL: CVaR dispatch ablation — best CVaR variant 44.11% PnL capture; stochastic λ=0 achieved 53.32%; CVaR did NOT beat mean-price stochastic MIP; no variant beats 90.76% current best; 21% FPR in spike scenarios causes over-hedging | pnl_capture: 44.11% (CVaR best), 53.32% (stochastic λ=0)

5-variant ablation, 10 folds, spike scenarios from SpikeScenarioGenerator. Non-anticipativity equivalence confirmed at 0.000 EUR deviation (correctness check passed). CVaR(λ=0.1): 44.11%, CVaR(λ=0.2): below that. Stochastic λ=0: 53.32%. Diagnosis: 21% FPR in spike scenarios means ~1/5 scenario-hours falsely flagged as spikes, causing the CVaR penalty to conserve energy during non-spike hours and depress mean PnL more than the spike-capture gains. Note: XGBoost forecast loading failed due to timestamp gaps — variants 1&2 used lag-38 proxy; the CVaR vs stochastic comparison on shared spike scenarios is valid. lambda=0 correctness invariant confirmed. 7 plots saved. Tests: 270 passed. Direction [done].
Results: `experiments/results/spike_iter03_cvar_dispatch/`

## 2026-05-10 | spike_prediction_cvar | Iteration 2: scenario generator — spike coverage 91.7%, FPR 21.0%, Brier 0.127→0.051 with isotonic calibration, non-anticipativity equivalence confirmed, CVaR gap E[PnL]=661 vs CVaR=12 EUR confirms genuine tail risk signal | pnl_capture: no_result

Spike scenario generator (SpikeScenarioGenerator): calibrated XGBoost + Bernoulli+persistence sampling (γ=1.5) + empirical quarter-conditional spike CDF. 8-fold walk-forward. Spike coverage 91.7% (target >60% ✓). FPR 21.0% (target <25% ✓ — but borderline; this later caused over-hedging in iter 3). Isotonic calibration reduced Brier from 0.127 to 0.051. Non-anticipativity equivalence confirmed. CVaR gap of 649 EUR (E[PnL]=661 vs tail CVaR=12) shows scenarios have genuine tail risk content. Stop condition NOT triggered. Tests: 260 passed (20 new).
Results: `experiments/results/spike_iter02_scenario_generator/`

## 2026-05-10 | spike_prediction_cvar | Iteration 1: spike classifier LR vs XGBoost — XGBoost AUROC=0.9637±0.0384 (AP=0.7358, Brier=0.1273, P@10%=0.4167), LR AUROC=0.8384±0.1426 (AP=0.4609); XGB outperforms LR on all metrics; residual_demand_da and wind_speed_100m_da are top features; hard stop NOT triggered | pnl_capture: no_result

10-fold walk-forward (8 valid folds with spikes, 2 folds had no spikes in test window); regime-relative rolling-p90 threshold (90-day, 24h-lagged). XGBoost: AUROC 0.8788–1.0000 across folds, very low variance (±0.038). LR: more variable (±0.143) with AUROC as low as 0.58 on fold 1. XGB Brier score 0.127 vs LR 0.157 — XGB better calibrated. Precision@top-10%: XGB 0.417 vs LR 0.292. Top XGB features: residual_demand_da, wind_speed_100m_da, cloudcover_da, sin_hour. LR top features: sin_hour, cos_hour, sin_doy (over-relies on calendar features). Calibration: both models underestimate high probabilities (flat toward high end) — isotonic calibration in iter 2 recommended. Results: `experiments/results/spike_iter01_spike_classifier/20260510_140245/`. Tests: 240 passed.

## 2026-05-10 | nwp_causal_pipeline | Iteration 3: wind NWP forecast + 3-fold causal pipeline — RF(NWP) onshore +23.56 pp WAPE uplift, offshore +41.52 pp; causal NWP pipeline 63.06% capture (vs 21.39% iter-12 baseline) | pnl_capture: no_result (3-fold proxy only, not 10-fold canonical)

Wind NWP forecast: 5-fold walk-forward, 38h horizon, absolute MW targets. RF(base) onshore 93.99% → RF(NWP) 70.43% WAPE (+23.56 pp); RF(base) offshore 131.27% → RF(NWP) 89.74% WAPE (+41.52 pp). The cubic wind speed term (power curve) is key for nonlinear feature capture. North Sea NWP provides strong offshore signal. 3-fold causal pipeline (QuarterConditionedResidualPriceCurve + RF NWP solar/onshore/offshore + actual demand oracle): aggregate capture 63.06% (fold 1: 37%, fold 2: 75%, fold 3: 63%). Hard stop NOT triggered (63% > 40%). Primary remaining bottleneck: wind forecast WAPE (70–90%) and absence of demand forecast model. 12 plots saved. Tests: 228 passed.

## 2026-05-10 | nwp_causal_pipeline | Iteration 3: wind NWP forecast — RF(NWP) onshore −23.6 pp WAPE (94% → 70%), offshore −41.5 pp (131% → 90%); 3-fold causal pipeline 63.06% capture vs iter-12 baseline 21.39%; hard-stop threshold NOT triggered | pnl_capture: 63.06% (3-fold proxy, not canonical 10-fold)

Wind NWP features (wind_speed_100m_da, wind_speed_100m_da_cubed, wind_dir_sin/cos_da, surface_pressure_da) for both onshore (DE_LU parquet) and offshore (North Sea parquet with nwp_ns_ prefix). 5-fold walk-forward, 38h horizon, absolute MW targets. RF(NWP) outperforms RF(base) on all folds for both targets. 3-fold causal pipeline with QuarterConditionedResidualPriceCurve and actual demand oracle: aggregate capture 63.06% (fold 1: 37.16%, fold 2: 75.26%, fold 3: 63.29%). Stop condition check: 63.06% > 40% — NOT triggered. Demand oracle used — replacing with a real demand forecast in iter 4 will degrade somewhat. Key finding: NWP wind features provide the largest single WAPE improvement of any component so far (41.5 pp offshore). 12 diagnostic plots saved.
Results: `experiments/results/nwp_iter03_wind_nwp_forecast/20260510_101204/`

## 2026-05-10 | nwp_causal_pipeline | Iteration 2: solar NWP forecast — RF(NWP) wins at 37.47% WAPE vs Ridge(base) 53.88% WAPE; NWP provides +12 pp over Ridge base (well above 5 pp threshold); RF beats Ridge+NWP by further 4.4 pp | pnl_capture: no_result

Solar gen_solar absolute MW, 10-fold walk-forward validation, 38h horizon, post-2019. Ridge(base) 53.88% ± 8.57%, Ridge(NWP) 41.84% ± 6.74%, RF(NWP) 37.47% ± 6.57%. Stop condition not triggered. NWP cloud cover and radiation features (24h-lagged _da) are strong predictors. RF captures the nonlinear cloudcover × hour interaction better than Ridge; RF also nearly eliminates the +5,386 MW systematic overestimate bias that Ridge(base) has. Key infrastructure fix: `_last_window_raw` added to both Ridge and RF forecasters to preserve NWP source columns through the predict() call. 7 diagnostic plots saved. Recommendation for iter 3: use RF as primary model for wind NWP forecasting.

## 2026-05-10 | nwp_causal_pipeline | Iteration 1: wind cap audit + Open-Meteo NWP fetch — onshore clip 32.2%, offshore clip 59.7%, absolute MW target confirmed; NWP real ERA5 data fetched (59,159 rows, 0% NaN for all 6 variables) | pnl_capture: no_result

Wind cap audit (post-2019): gen_wind_onshore exceeds reported cap in 32.2% of hours (median ratio 0.648, p75 = 1.21); gen_wind_offshore exceeds cap in 59.7% of hours (median ratio 1.356 — cap column is systematically underreported). This confirms R2: absolute MW is the only valid wind generation target. Open-Meteo Historical Archive (ERA5-based) fetched successfully for DE_LU centroid (51°N, 10°E) and North Sea (55°N, 8°E), 2019–2025, 6 NWP variables; inner join with market data gives 59,159 rows with 0% NaN across all variables. NWP parquets saved permanently at `data/nwp/`.

## 2026-05-09 | merit_order_modeling | Iteration 12 FINAL: stochastic causal dispatch POC — stochastic greedy variants underperform; best causal pipeline remains deterministic point at 21.39% capture; direction complete | pnl_capture: 21.39%

Ran final bounded stochastic dispatch POC. Complexity: 10 folds × 38h × 5 greedy strategies. No XGBoost, no retraining. MIP skipped because current multi-scenario MIP only enforces first-hour non-anticipativity, not a clean full-horizon non-anticipative benchmark.

Strategy ranking:
- deterministic_primary: 686.63 EUR, 21.39% capture.
- scenario_q90_aggressive: 273.84 EUR, 8.53% capture.
- scenario_mean: 246.18 EUR, 7.67% capture.
- quantile_filtered_q10_q90: 238.02 EUR, 7.41% capture.
- scenario_q50: 140.71 EUR, 4.38% capture.

Final diagnosis:
- Stochasticity is conceptually necessary for shortage spikes, but this scenario generator is too biased/conservative for dispatch.
- Main blockers are price synthesis error, wind/solar forecast error, missing import/export/flexible supply layers, and undercovered true spike hours.
- Current causal stack is explainable but not competitive with locked direct-price baseline 85.76% or v1 best 90.76%.

Future ideas:
- Add import/export residual supply layer.
- Add weather/NWP for wind and solar.
- Replace step stack with probabilistic residual-demand-to-price curve.
- Model scarcity spikes directly with event-conditioned tails.
- Implement full-horizon non-anticipative stochastic MIP before trusting stochastic dispatch PnL.

Results: `experiments/results/merit_order_iter12_stochastic_dispatch_final/20260509_184714/`
Tests: `ruff check experiments/merit_order_iter12_stochastic_dispatch_final.py` passed; script ran successfully.
PnL delta vs locked baseline: −64.37 capture points.

## 2026-05-09 | merit_order_modeling | Iteration 11: joint price scenario synthesis — q90 overall coverage 93.2%, but top-decile spike q90 coverage only 60.5%; ready for small stochastic dispatch POC | pnl_capture: no_result

Ran joint demand + renewable + price scenario POC. Complexity: 10 folds × 38h × 20 scenarios. No XGBoost, no retraining, no MIP. Block residual bootstrap preserves component co-movement; scarcity states receive sampled upside price-tail premia.

Key findings:
- Price q10/q50/q90 coverage = 0.308/0.626/0.932. Overall q90 coverage is close to target.
- Distribution is conservative/upward shifted: q10 and q50 cover too often.
- Top-decile actual price threshold = 130.53 EUR/MWh. q90 covers only 0.605 of these spike hours.
- Scenario marginal layers: scarcity 2,959/7,600 scenario-hours, fossil gas 2,360, hard coal 800, lignite 700.
- Tail scenarios help but still miss real shortage spikes. Iter 12 should use scenarios for stochastic dispatch and report this residual risk.

Results: `experiments/results/merit_order_iter11_joint_price_scenarios/20260509_184351/`
Tests: `ruff check experiments/merit_order_iter11_joint_price_scenarios.py` passed; script ran successfully.
PnL delta vs locked baseline: no_result (scenario synthesis only; dispatch PnL deferred to iter 12).

## 2026-05-09 | merit_order_modeling | Iteration 10: stochastic renewable forecast POC — cheap residual bootstrap gives usable wind quantiles but undercovers solar; no PnL yet | pnl_capture: no_result

Ran first stochastic renewable POC. Complexity: 3 targets × 10 folds × 38h × 3 quantiles × 20 scenarios. No XGBoost, no retraining, no MIP. Chosen branch: leave-one-fold-out residual bootstrap around saved iter-7 point forecasts, bucketed by target and forecast size.

Key findings:
- Wind_offshore coverage q10/q50/q90 = 0.121/0.503/0.853. q10-q90 interval coverage = 0.732.
- Wind_onshore coverage q10/q50/q90 = 0.153/0.461/0.879. q10-q90 interval coverage = 0.726.
- Solar coverage q10/q50/q90 = 0.224/0.368/0.597. q10-q90 interval coverage = 0.484. Solar bootstrap intervals are too narrow and biased low.
- Interval widths: solar 6.7 GW, offshore 17.9 GW, onshore 62.6 GW.
- Produced component renewable scenarios and total-renewable scenario traces.
- Iter 11 should add demand uncertainty, preserve cross-target dependence, and create scarcity-conditioned high-price tails. Do not spend iter 11 tuning solar quantiles.

Results: `experiments/results/merit_order_iter10_stochastic_renewable_poc/20260509_183958/`
Tests: `ruff check experiments/merit_order_iter10_stochastic_renewable_poc.py` passed; script ran successfully.
PnL delta vs locked baseline: no_result (renewable stochastic POC only; price scenarios and PnL deferred).

## 2026-05-09 | merit_order_modeling | Iteration 9: deterministic causal pipeline end-to-end — primary point pipeline captures only 21.39% PnL; perfect-input stack captures 51.42%; proceed to stochastic Phase D | pnl_capture: 21.39%

Ran bounded deterministic POC using saved iter-7 component forecasts and iter-8 stack synthesis. Complexity: 10 folds × 38h × 3 variants; no retraining, no XGBoost, no quantiles, no stochastic scenarios, no MIP loop.

Key findings:
- Primary deterministic causal pipeline: price WAPE 54.18%, bias +28.59 EUR/MWh, greedy PnL 686.63 EUR, PnL capture 21.39%.
- Delta vs locked baseline capture 85.76%: −64.37 points. Delta vs v1 best 90.76%: −69.37 points.
- Perfect-input stack on the same folds: price WAPE 27.49%, PnL capture 51.42%. Synthesis error alone is large; forecast-input error roughly doubles price WAPE.
- Component errors: solar MW WAPE 34.20% with −14.9 GW mean bias; wind_onshore MW 58.93%; wind_offshore MW 81.31%; demand MW 3.15%.
- Offshore Ridge sensitivity is nearly identical to primary: 54.04% WAPE, 21.46% PnL capture. Offshore model choice is not the bottleneck.
- Scarcity remains over-assigned: 175/380 primary hours and 154/380 perfect-input hours. Treat scarcity as missing imports/exports/storage/flexible behavior, not literal shortage.
- Conclusion: deterministic point pipeline failed. Continue to iter 10-12; stochastic scenarios are mandatory because median/point prices cannot represent shortage-driven spikes.

Results: `experiments/results/merit_order_iter09_causal_pipeline/20260509_183440/`
Tests: `make test-file FILE=tests/test_merit_order_supply_stack.py` passed 8 tests; `make test-file FILE=tests/test_ridge_forecaster.py` passed 18 tests; `make test-file FILE=tests/test_random_forest_forecaster.py` passed 22 tests; `ruff check experiments/merit_order_iter09_causal_pipeline.py` passed.
PnL delta vs locked baseline: −64.37 capture points.

## 2026-05-09 | merit_order_modeling | Iteration 8: empirical supply stack and deterministic price synthesis — perfect-input stack reaches 29.94% post-2019 price WAPE and 28.02% post-nuclear-exit; synthesis layer is a major error source | pnl_capture: no_result

Implemented deterministic merit-order stack primitives in `src/energy_trading/merit_order/supply_stack.py`: `SupplyStack`, `build_supply_stack()`, `synthesise_price()`, and `marginal_layer()`. Added 8 focused tests.

Ran historical validation with actual low-cost generation, actual demand, and actual dispatchable/flexible availability. Layer costs are quarterly median observed prices by assigned marginal layer, with monotonicity enforced and global medians used for sparse layer/quarter combinations. For historical validation, available capacity is `max(cap_*, actual gen_*)` to avoid false scarcity from known cap-column underreporting. Flexible/other layers include hydro reservoir, pumped hydro, and other generation.

Key findings:
- Perfect-input price synthesis WAPE = 29.94% post-2019; MAE 28.64 EUR/MWh; RMSE 46.84; bias +9.28 EUR/MWh.
- Post-nuclear-exit WAPE = 28.02%; MAE 23.96 EUR/MWh; RMSE 35.72; bias +10.85 EUR/MWh.
- Fossil gas is the largest assigned marginal layer (20,863 hours) and is the best-behaved large bucket (18.83% WAPE).
- Scarcity is still the second-largest assigned layer (14,676 hours) with +38.28 EUR/MWh bias. Treat this as a modeling bucket for missing imports/exports, storage/flexible behavior, and capacity-accounting limits, not literal lost load.
- Renewable-surplus hours have very high WAPE (93.96%), showing that negative-price and curtailment/bidding behavior needs a separate treatment later.
- Worst quarters are 2019-2020, especially 2020Q2 (148.54% WAPE), so post-nuclear-exit is the cleaner current-market validation window.
- Iter 9 should run the end-to-end deterministic causal pipeline but explicitly decompose perfect-input synthesis error, forecast-input synthesis error, and trading PnL.

Results: `experiments/results/merit_order_iter08_supply_stack_curve/20260509_175543/`
Tests: `make test-file FILE=tests/test_merit_order_supply_stack.py` passed 8 tests.
PnL delta vs locked baseline: no_result (price-synthesis validation only; trading PnL deferred to iter 9).

## 2026-05-09 | merit_order_modeling | Iteration 7: RF upgrade/control comparison — RF wins solar and demand, Ridge retained for wind_onshore, wind_offshore RF is marginal; no PnL yet | pnl_capture: no_result

Ran canonical 10-fold, 38h, forecast_hour=10 Ridge-vs-RandomForest comparison for solar, wind_onshore, wind_offshore, and demand. Implemented `RandomForestForecaster` as a direct multi-step `IForecaster` sibling of `RidgeForecaster`.

Key findings:
- Solar: RF is a clear upgrade. Utilisation WAPE improves from Ridge 43.46% ± 4.74% to RF 6.79% ± 4.04%. Downstream-facing solar MW WAPE improves from Ridge 58.49% ± 6.26% to RF 32.28% ± 10.14%.
- Solar diagnostics confirm the non-linear, zero-inflated structure: Ridge overpredicts night/low-utilisation hours and underfits high-utilisation daylight shape; RF learns the day/night envelope and high-utilisation regime.
- Demand: RF is a clear upgrade. Demand_relative WAPE drops from Ridge 18.05% ± 1.24% to RF 2.96% ± 1.13%, confirming the iter-6 intraday/holiday residual pattern was nonlinear.
- Wind onshore: keep Ridge. RF worsens mean WAPE and variance (Ridge 84.25% ± 63.71% vs RF 92.28% ± 79.43%).
- Wind offshore: RF technically wins mean WAPE, but only marginally (118.27% ± 92.41% vs Ridge 119.38% ± 81.42%). Treat as low confidence and carry a Ridge/RF sensitivity into iter 8.
- Iter 8 should build the supply stack using RF solar converted to MW, Ridge wind_onshore MW, RF demand_relative scaled to MW, rolling means for hydro/small renewables, and explicit wind_offshore sensitivity.

Results: `experiments/results/merit_order_iter07_rf_upgrade/20260509_143020/`
Tests: `make test-file FILE=tests/test_ridge_forecaster.py` passed 18 tests; `make test-file FILE=tests/test_random_forest_forecaster.py` passed 22 tests.
PnL delta vs locked baseline: no_result (input forecast/model-selection iteration; PnL deferred to iter 9).

## 2026-05-09 | merit_order_modeling | Iteration 6: demand forecast — RidgeCV on demand_relative (demand/rolling_7d_mean) achieves WAPE 18.16% ± 1.25%; demand is 2.4× more predictable than solar; large intraday bias (+49k MW night over-forecast, −30k MW evening under-forecast) indicates RF upgrade needed in iter 7 | pnl_capture: no_result

Post-2019 data (58,992 rows after NaN drop). Target: demand_relative = demand/rolling_7d_mean.

Key findings:
- WAPE = 18.16% ± 1.25% (10-fold, 38h horizon, forecast_hour=10). Narrow fold range: 16.67%–20.85%. No synoptic-event spikes like wind. Demand is the most predictable component of the merit-order pipeline at linear level.
- Mean normalised bias = −0.03 (effectively unbiased). Rolling normalisation successfully removes the structural demand drift (electrification, gas crisis, energy efficiency).
- Critical bias-by-hour finding: systematic intraday bias in absolute MW. Over-forecast overnight (01:00–03:00 UTC: +35k to +49k MW); under-forecast evening peak (19:00–21:00 UTC: −22k to −30k MW). Classic non-linear demand profile — the cyclic features encode the smooth average; actual demand has a sharper evening ramp and lower overnight floor than sin/cos can represent.
- Bias-by-day-of-week: weekday under-forecast (−9k to −22k MW Monday–Friday); near-zero weekend bias. Holiday flag partially captures this but cannot distinguish school-holiday vs Ascension-Thursday-type patterns.
- Decision: RF upgrade for demand is RECOMMENDED in iter 7. Non-linear intraday structure is significant (~40–50k MW = ~15–20% of mean demand at night). Ridge is a good linear baseline but leaves systematic structure on the table.
- No new source files. 106 tests passing.
PnL delta vs locked baseline: no_result (generation/demand forecast; PnL evaluation deferred to iter 9).

## 2026-05-09 | merit_order_modeling | Iteration 5: remaining renewables forecast — critical cap column data quality failure discovered; wind_onshore WAPE 69.18% ± 44.81%, wind_offshore 60.45% ± 40.22% (both inflated by cap-clipping); hydro_ror 0.87% and small_renewables 0.98% (trivially constant after clipping); wind is hardest to forecast | pnl_capture: no_result

Post-2019 data (59,159 rows). Four targets evaluated with RidgeForecaster (target-specific feature sets).

Key findings:
- CRITICAL: cap_* columns are severely unreliable for hydro_ror (gen/cap mean=1.645), biomass (2.09), waste (1.70), geothermal (1.88), other_renewable (1.31), and wind_offshore (1.46). Only cap_solar is valid (0.43).
- After clipping gen/cap to [0,1]: hydro_ror and small_renewables are essentially constant ~1.0. WAPE appears excellent (0.87%, 0.98%) but the model is predicting a near-constant series with near-zero variance — trivially easy, no informational content.
- Wind offshore: 60% of hours clipped to 1.0. Model predicts continuous [0,1] but actuals are heavily censored. Mean bias = +0.078 (systematic over-forecast of clipped hours).
- Wind onshore: 32% of hours clipped. WAPE 69.18% ± 44.81%. Folds 2 (2025-04-29, 156%) and 9 (2025-09-09, 152%) are synoptic event spikes. Excluding spikes, median fold WAPE ~41–43% (comparable to solar).
- Wind onshore bias-by-hour: systematic under-forecast at 10:00–16:00 UTC (mean residual −0.05 to −0.13) — non-linear diurnal interaction that Ridge cannot capture.
- Design change for iter 6+: use absolute generation (MW) as target for all plant types except solar. Cap columns are NOT suitable for utilisation-rate normalisation.
- Wind targets are primary candidates for RandomForest upgrade in iter 7 (non-linear residuals confirmed).
No new source files added. 106 tests passing.
PnL delta vs locked baseline: no_result (generation forecast; PnL evaluation deferred to iter 9).

## 2026-05-09 | merit_order_modeling | Iteration 4: RidgeForecaster implemented (DMS, sklearn RidgeCV) + solar utilisation-rate forecast — mean WAPE 43.46% ± 4.74% (10-fold, 38h horizon); summer folds 39–41%, September folds 50–54%; DMS origin-feature bug found and fixed | pnl_capture: no_result

Post-2019 data (59,159 rows). Target: gen_solar / cap_solar (utilisation rate).
Key findings:
- RidgeForecaster (DMS) successfully implemented with IForecaster interface. 18 new tests. All 106 pass.
- Mean WAPE = 43.46% ± 4.74% — within the expected 30–50% range for solar without NWP input.
- Per-fold pattern: summer (Jun–Aug) 39–41% WAPE; September 50–54%. The deterioration in autumn is driven by rapid solar angle decline and higher cloud-cover variability at the season transition.
- Bias = +0.031 (slight over-forecast; model predicts seasonal mean, actual autumn amplitude is lower).
- Critical bug fixed: initial predict loop built features autoregressively (per future step), causing ~98% WAPE due to compounding errors in nighttime zero hours. Correct DMS: build features at forecast origin only, apply all horizon models to the same feature vector.
- Naive lag-168h in-sample WAPE: 17.6% (comparison reference; the out-of-sample folds at 2025 are harder due to structural drift).
Implemented: src/energy_trading/forecast/models/linear/ridge_forecaster.py (RidgeForecaster). Tests: 106 passed (18 new).
PnL delta vs locked baseline: no_result (generation forecast; PnL evaluation deferred to iter 9).

## 2026-05-09 | merit_order_modeling | Iteration 3: generation profile statistics — solar IQR widening +6,211 MW/year (growing capacity), wind_onshore +784 MW/year, gas intraday peak confirmed 17:00 UTC; Ridge feature set for iter 4 fully specified | pnl_capture: no_result (analysis iteration)

Post-2019 data (59,159 rows). Computed year×week, year×hour, and hour-of-day statistics for 9 plants.
Key findings:
- Solar IQR trend: +6,211 MW/year — widening variability driven by capacity additions. Rolling ≤ 365d windows empirically justified.
- Wind onshore IQR trend: +784 MW/year; wind offshore: +72 MW/year. Wind variability growing but slower.
- Solar intraday peak: 11:00 UTC (79,895 MW mean). Sharp daily cycle → sin/cos hour encoding is essential.
- Wind onshore intraday: weak variation, peak ~20:00 UTC. Dominated by synoptic variation (lag-48h/72h > lag-24h for wind).
- Fossil gas intraday peak: 17:00 UTC (evening ramp), minimum overnight. Confirms gas = marginal plant at evening demand peak.
- Feature set confirmed for Ridge solar forecaster (iter 4): sin/cos hour, sin/cos day-of-year, lag-24h util, lag-168h util, rolling-7d mean util.
Implemented: src/energy_trading/analysis/generation_profiles.py with compute_generation_profiles(). Tests: 88 passed (8 new).
PnL delta vs locked baseline: no_result (descriptive iteration).

## 2026-05-09 | merit_order_modeling | Iteration 2: censoring diagnostic — theory largely confirmed; gen_waste borderline-CENSORED (r=0.158), gen_nuclear surprisingly CENSORED in pre-2023 data (small-sample artifact); bid-price proxy degenerate for oil and cheap renewables | pnl_capture: no_result (analysis iteration)

Post-2019 data (59,159 rows). Pearson correlation of gen/cap vs price for 14 plant types. Key findings:
- CENSORED (r > 0.15): hard_coal (0.592), lignite (0.495), nuclear (0.230), fossil_gas (0.180), waste (0.158)
- ANTI_CORRELATED (r < -0.15): wind_onshore (−0.268), hydro_ror (−0.248), wind_offshore (−0.194)
- UNCENSORED: solar (−0.135), oil (−0.128), coal_gas, biomass, geothermal, other_renewable
- Surprise: gen_waste is borderline CENSORED — treat as UNCENSORED to avoid feedback loop in forecaster
- Surprise: gen_oil is UNCENSORED (too sparse for reliable correlation), not CENSORED as theory predicts
- Empirical bid prices: proxy is degenerate for oil (59,118 "marginal" hours — vacuous condition) and renewables (only 11 marginal hours each). Fossil plant estimates (lignite 138 EUR/MWh, hard_coal 138, gas 142) are within LCOE ranges but dominated by 2022 energy crisis.
- Hydro RoR confirmed weather-driven (ANTI_CORRELATED) — zone-split artifact in absolute MW, but forecasting target is utilisation rate so post-2019 data sufficient.
- Key implication for iter 8: do NOT use the simple marginal-proxy bid price table for supply-stack calibration; use time-conditioned regression (quarterly cross-sections) to isolate plant-type prices from crisis periods.
Implemented: src/energy_trading/analysis/censoring_diagnostics.py. Tests: 80 passed (unchanged).
PnL delta vs locked baseline: no_result (descriptive iteration).

## 2026-05-09 | merit_order_modeling | Iteration 1: historical generation mix analysis — all columns present, nuclear exit confirmed, utilisation>1 anomaly in early capacity data | pnl_capture: no_result (pure analysis iteration)

Loaded DE_LU_market_data_20150101_20251001.parquet (94,224 rows × 62 cols). All 16 gen_* and 16 cap_* columns present. Key findings:
- Nuclear: 38,522 MW mean → 0 after 2023-04-15. Hard structural break confirmed.
- Lignite: −50.6%; hard coal: −67.4%; fossil gas: +126% (gas fills the gap).
- Solar: +153% mean hourly gen, installed capacity ~3x. Wind offshore: +181%.
- Utilisation rate > 1.0 for lignite/hard_coal in 2015–2018 → capacity data underreported in early years (pre DE_AT_LU zone split). Do not use raw utilisation for calibration before 2019.
- Hydro run-of-river: −59% — likely Austria zone-split artifact (AT left DE_AT_LU in 2018), not genuine decline.
Scaffolding created: src/energy_trading/merit_order/ (plant_taxonomy.py), analysis/, forecast/models/linear/.
PnL delta vs locked baseline: no_result (descriptive iteration).

## 2026-05-09 | stochastic_program | Iteration 1: two-stage non-anticipativity confirmed as strictly worse than deterministic MIP | -9.3% relative loss vs det MIP on same folds; +125.04% vs locked baseline (fold selection artifact)

Ran a 3-fold backtest (Aug–Sep 2025, n_estimators=100, horizon=38h) comparing:

1. **det_mip_q50**: deterministic single-scenario MIP on MSE q50 point forecast — 746.16 EUR/fold
2. **two_stage_q50_recourse**: two-stage MIP with non-anticipativity at h=0, q50 recourse — 676.67 EUR/fold (−9.3% vs det)
3. **two_stage_q10_recourse**: same but q10 recourse (conservative) — 582.25 EUR/fold (−22% vs det)

Two-stage loses all 3 folds to deterministic MIP (0/3 wins). Mean loss: −69.5 EUR/fold.
Confirms theoretical prediction: non-anticipativity is strictly more constrained and
cannot improve PnL when the deterministic forecast already captures price direction.
3 scenarios (q10/q50/q90) produce an over-conservative hedge. Solve time unaffected (<0.03s).

Note: 3 folds are high-volatility Aug–Sep 2025 outliers (~2.7× locked baseline per-fold PnL).
Absolute comparison to locked baseline (85.76%) is not meaningful.

Results: `experiments/results/stochastic_two_stage_mip.md`

**PnL delta vs locked baseline (85.76%): fold selection artifact makes absolute delta unreliable (+125% spurious). Key finding: two-stage underperforms det MIP by −9.3% (−69.5 EUR/fold) on the same folds.**

---

## 2026-05-09 | uncertainty_modelling | Iteration 4 [DONE]: MIP dispatch vs greedy — MILP doubles PnL; stochastic averaging slightly underperforms deterministic MIP | MIP-MSE: +100% over greedy (+385 EUR/fold); MIP-3scenario: +81% over greedy (+313 EUR/fold)

Ran a 3-fold backtest comparing four dispatch strategies (n=300, horizon=38h, canonical XGBoost):

1. **Greedy MSE**: 383.99 EUR/fold (baseline within these 3 folds)
2. **MIP MSE**: 769.13 EUR/fold (+385.14 EUR/fold, +100%) — BEST
3. **MIP q50**: 740.82 EUR/fold (+356.83 EUR/fold, +93%)
4. **MIP stochastic 3-scenario**: 696.71 EUR/fold (+312.72 EUR/fold, +81%)

All three MIP variants win all 3 folds. Key finding: dispatch algorithm is the bottleneck, not
the forecast. Switching from greedy to MILP dispatch gives ~2x PnL even with identical forecasts.

Stochastic scenario averaging (q10/q50/q90 averaged dispatch) underperforms deterministic MIP by
9.4% because the optimizer must hedge against the extreme scenarios, reducing aggressiveness.

Bug fixed: `prices_to_single_scenario()` had a NumPy datetime64 arange bug — fixed with
`np.timedelta64` loop. MIP strategies now work correctly.

Results: `experiments/results/uncertainty_stochastic_mip.md`

**PnL delta vs locked baseline (85.76%): not directly comparable (3-fold subset). Within-experiment greedy vs MIP-MSE: +100% (+385 EUR/fold).**

---

## 2026-05-09 | uncertainty_modelling | Iteration 3: quantile trading strategies — q50 and conservative q10/q90 both underperform MSE point forecast | best: 90.14% (point), worst: 85.40% (conservative)

Ran a 10-fold greedy backtest (n=300, horizon=38h, canonical protocol) comparing three strategies:

1. **Point forecast (MSE)**: 2893.76 EUR, 90.14% capture (+4.38% vs locked baseline) — best result
2. **Q50 trading**: 2846.93 EUR, 88.68% capture (+2.92% vs locked baseline) — −46.83 EUR vs point
3. **Conservative quantile (q10↓, q90↑)**: 2741.55 EUR, 85.40% capture (−0.36% vs locked baseline) — below locked baseline

Root cause: pinball-loss q50 is smoother/more regressed than MSE → slightly worse hour-ranking.
Conservative q10/q90 restricts eligible dispatch windows without adding new ranking information —
fold 5 alone lost 126.63 EUR vs point forecast.

**Conclusion**: Naive substitution of quantile outputs into the greedy loop does not help.
Quantile information must flow through stochastic MIP or CVaR optimization to have value.

Results: `experiments/results/uncertainty_quantile_trading.md`

**PnL delta vs locked baseline (85.76%): best strategy (point) = +4.38% (90.14%). Conservative = −0.36%.**

---

## 2026-05-09 | uncertainty_modelling | Iteration 2: research + documentation only — implementation already existed | no_result

Discovered that `MLForecastXGBoostMultiQuantile` (p10/p50/p90 via `objective="reg:quantileerror"`),
`QuantileInterpolatedScenarioGenerator` (independent uniforms + empirical copula), and 31 passing tests
already exist in the codebase. The direction file was out of date. No new code was written.

Updated direction file: filled in "Current Approach" and "Potential Pitfalls" sections.

Key insight: the full quantile forecasting + scenario generation stack is ready. The only remaining task
is an experiment comparing point-forecast greedy trading vs quantile-informed trading under the canonical
evaluation protocol (ForecastValidator, 10 folds, greedy PnL).

PnL delta vs locked baseline: no_result (no experiment run this iteration).

---

## 2026-05-09 | uncertainty_modelling | Iteration 1: FAILED — subagent terminated mid-experiment | no_result

Subagent hit a silent failure while running the quantile XGBoost experiment. No code changes were
written, no state was updated. Iteration burned. iteration_count incremented to 1.

---

## 2026-05-09 | forecast_error_analysis | Iteration 4 (FINAL): spike indicator (p20, lag-168) underperforms residload168 | best result: residload168 at +5.00% vs locked baseline

Final iteration for this direction. Two tasks completed:

**Task A — Baseline discrepancy resolved**: The locked baseline (85.76%) used a richer `lag_transforms` dict (RollingMin + RollingMax on lag-1, lag-24, lag-168) removed in the `simplify codebase` commit (9c4c120). The simplification accidentally *improved* performance — current code without those transforms scores 90.14%. The RollingMin/RollingMax features were not removed for performance reasons; they were removed as part of a general code simplification. The discrepancy is fully explained.

**Task B — Spike indicator results**:
- `MLForecastXGBoostWithSpikeIndicator`: binary `low_resid_lag168 = 1 if residual_load < p20(trailing 168h)`, lag-168
- 2874.56 EUR, 89.54% capture — **−19.20 EUR (−0.60%) vs in-experiment baseline**
- Worse than both baseline and residload168. Binary discretization loses amplitude information that helps the model.

**Direction summary (all 4 iterations)**:
- Best result: `MLForecastXGBoostWithResidualLoad(resid_lags=[168])` at 90.76% (+5.00% vs locked baseline)
- In-experiment marginal value of residload168 feature: +0.62% (+20.15 EUR)
- Feature engineering improvements appear close to ceiling for this model family

**PnL delta vs locked baseline: best = +5.00% (2913.91 EUR, 90.76% capture). Spike indicator: +3.78%. Direction marked [done].**

---

## 2026-05-09 | forecast_error_analysis | Iteration 3: residual load lag-168 only (n=300, greedy, 38h) | +5.00% vs locked baseline, +0.62% vs replicated baseline

First apples-to-apples comparison vs locked baseline. Used exact same evaluation protocol: ForecastValidator fold selection (10 folds, forecast_hour=10, test_frequency_days=19), forecast_horizon=38h, greedy PnL, n_estimators=300.

Results:
- XGB-residload168 (n=300, h=38): 2913.91 EUR (90.76% capture) — **+5.00% vs locked baseline**
- XGB-baseline (n=300, h=38): 2893.76 EUR (90.14% capture) — +4.38% vs locked baseline
- In-experiment delta (residload168 vs baseline): +20.15 EUR, +0.62% capture

Key finding: The in-experiment baseline (90.14%) already exceeds the locked baseline (85.76%) because the locked baseline used additional RollingMin/RollingMax features not in current code. The true marginal value of residual_load lag-168 is +0.62% (+20.15 EUR). Concentrated in fold 6 (+32.26 EUR); without fold 6 the result is slightly negative (-12 EUR).

**PnL delta vs locked baseline: +5.00% (2913.91 EUR, 90.76% capture). This is valid but must be interpreted with the caveat that the replicated baseline already beats the locked baseline by +4.38%.**

---

## 2026-05-09 | forecast_error_analysis | Iteration 2: residual load (demand - renewables) near-neutral | -0.07% within experiment, no_result vs locked baseline

Tested `MLForecastXGBoostWithResidualLoad`: adds lag-24 and lag-168 of residual_load = demand - gen_solar - gen_wind_onshore - gen_wind_offshore as a single composite feature. Same 10-fold setup as iteration 1, n_estimators=50.

Results vs plain XGBoost (same params):
- XGB-residload: 4827.27 EUR (96.78% capture within experiment)
- XGB-plain:     4830.76 EUR (96.85% capture within experiment)
- Delta: -3.50 EUR, -0.07% capture (dramatically better than raw physics: -66 EUR)

Improvement over raw physics: residual load is far less noisy. Fold 4 (June 5) gained +14.71 EUR (consistent with iter1 physics result). Folds 6 and 8 still lost (-7.5, -11.8 EUR) in deep summer. Net result slightly negative but close to neutral.

PnL delta vs locked baseline (85.76%): no_result — n=50 vs n=300 and different evaluation method makes direct comparison invalid.

Next: try residual_load with lag-168 only (drop lag-24 to eliminate daily noise) or run n=300 comparison for direct baseline delta.

---

## 2026-05-09 | forecast_error_analysis | Iteration 1: physical covariates (lag-24 solar/wind/demand) hurt PnL | -1.37% within experiment

Tested `MLForecastXGBoostWithPhysics`: adds lag-24 and lag-168 of gen_solar, gen_wind_onshore, gen_wind_offshore, demand as exogenous features. 10-fold walk-forward (2025-04-09 to 2025-09-27), 365-day train, n_estimators=50.

Results vs plain XGBoost (same params):
- XGB-physics: 4764.46 EUR (95.52% capture within experiment) 
- XGB-plain: 4830.76 EUR (96.85% capture within experiment)
- Delta: -66.30 EUR, -1.37% capture

Physics covariates hurt in summer folds (5-9, -11 to -34 EUR each) where day-to-day solar variability is high. Helped modestly in spring/autumn (folds 1, 4, 10).

PnL delta vs locked baseline (85.76%): no_result — different evaluation setup (n=50 vs n=300, MIP vs greedy). The experiment is internally consistent but not directly comparable.

Next: try residual_load = demand - (solar + wind) as feature — captures supply-demand balance better than raw generation.

---

## 2026-05-09 | Setup | Bootstrapped research infrastructure | —

Initialized autoresearch process. Established baselines from existing experiment reports:
- SeasonalNaive: 74.25% PnL capture (2,380.94 EUR)
- XGBoost baseline: 78.93% PnL capture (2,565.09 EUR)
- XGBoost + rolling features: **85.76% PnL capture (2,764.56 EUR)** ← current best

Created direction files for: forecast error analysis, uncertainty modelling,
stochastic program, CVaR optimization. Priority order reflects dependency chain.
