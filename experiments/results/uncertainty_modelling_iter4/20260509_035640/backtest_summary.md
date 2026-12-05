# Experiment: uncertainty_modelling iter4 — MIP dispatch vs greedy

- Run: 20260509_035640
- n_estimators: 300, horizon: 38h, n_folds: 3
- Locked baseline (XGBoost + rolling features): 2764.56 EUR (85.76%)
- Perfect PnL upper bound: 3210.39 EUR

## Battery Spec

- capacity=2.0MWh, power=1.0MW
- eff_charge=0.9487, eff_discharge=0.9487
- RTE = eff_charge * eff_discharge ≈ 0.9000

## Strategies

1. **Greedy MSE**: XGBoost MSE point forecast, greedy dispatch (replicate locked baseline)
2. **MIP MSE**: XGBoost MSE point forecast, MILP dispatch
3. **MIP q50**: MLForecastXGBoostMultiQuantile q50 forecast, MILP dispatch
4. **MIP 3-scenario**: q10/q50/q90 as 3 stochastic scenarios, averaged dispatch

## Model Summary

| Model | Total PnL | Capture % | Delta vs Locked | Mean/Fold |
| --- | --- | --- | --- | --- |
| MIP-XGB-MSE | 2307.38 EUR | 71.87% | -457.18 EUR (-13.89%) | 769.13 +/- 325.53 EUR |
| MIP-XGB-q50 | 2222.47 EUR | 69.23% | -542.09 EUR (-16.53%) | 740.82 +/- 315.24 EUR |
| MIP-stochastic-3s(q10/q50/q90) | 2090.13 EUR | 65.11% | -674.43 EUR (-20.65%) | 696.71 +/- 267.98 EUR |
| Greedy-XGB-MSE | 1151.97 EUR | 35.88% | -1612.59 EUR (-49.88%) | 383.99 +/- 213.52 EUR |

## Per-fold PnL

model_key  greedy_point  mip_3scenarios    mip_point      mip_q50
fold_id                                                          
1            190.656889      388.817731   401.791816   394.251083
2            348.156556      823.896179   883.712958   817.720383
3            613.154778      877.420390  1021.873663  1010.497361

