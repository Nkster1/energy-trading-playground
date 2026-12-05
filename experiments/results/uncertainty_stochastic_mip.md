# Experiment: uncertainty_modelling iter4 — MIP dispatch vs greedy

- Run: 20260509_035640
- n_estimators: 300, horizon: 38h, n_folds: 3 (reduced from 10 for speed; canonical protocol otherwise)
- Locked baseline (10-fold XGBoost + greedy): 2764.56 EUR (85.76%)
- Perfect PnL upper bound (10-fold): 3210.39 EUR

> Note: This experiment ran 3 folds, so "Capture %" is relative to the 10-fold perfect PnL
> and not directly comparable. Use per-fold mean PnL and relative delta vs greedy
> (within the same 3 folds) as the primary metrics.

## Battery Spec

- capacity=2.0MWh, power=1.0MW
- eff_charge=0.9487, eff_discharge=0.9487
- RTE = eff_charge * eff_discharge ≈ 0.9000

## Strategies

1. **Greedy MSE**: XGBoost MSE point forecast, greedy dispatch (replicate locked baseline)
2. **MIP MSE**: XGBoost MSE point forecast, MILP dispatch (BatteryOptimizer, single scenario)
3. **MIP q50**: MLForecastXGBoostMultiQuantile q50 forecast, MILP dispatch (single scenario)
4. **MIP 3-scenario**: q10/q50/q90 as 3 stochastic scenarios, averaged dispatch (ensemble MIP)

## Model Summary (3 folds)

| Model | Total PnL | Mean/Fold | Delta vs Greedy (within 3 folds) |
| --- | --- | --- | --- |
| MIP-XGB-MSE | 2307.38 EUR | 769.13 +/- 325.53 EUR | +385.14 EUR/fold (+100%) |
| MIP-XGB-q50 | 2222.47 EUR | 740.82 +/- 315.24 EUR | +356.83 EUR/fold (+93%) |
| MIP-stochastic-3s(q10/q50/q90) | 2090.13 EUR | 696.71 +/- 267.98 EUR | +312.72 EUR/fold (+81%) |
| Greedy-XGB-MSE | 1151.97 EUR | 383.99 +/- 213.52 EUR | baseline |

## Per-fold PnL

| Fold | Greedy MSE | MIP MSE | MIP q50 | MIP 3-scenario |
| --- | --- | --- | --- | --- |
| 1 (2025-08-21) | 190.66 | 401.79 | 394.25 | 388.82 |
| 2 (2025-09-09) | 348.16 | 883.71 | 817.72 | 823.90 |
| 3 (2025-09-28) | 613.15 | 1021.87 | 1010.50 | 877.42 |

## Win/Loss vs Greedy

- MIP-point wins: 3/3 folds, mean delta = +385.14 EUR/fold
- MIP-q50 wins: 3/3 folds, mean delta = +356.83 EUR/fold
- MIP-3scenario wins: 3/3 folds, mean delta = +312.72 EUR/fold

## Key Findings

1. **MIP dispatch dramatically outperforms greedy dispatch.** All three MIP variants win every
   fold by large margins (81–100% relative improvement per fold). This confirms that the primary
   bottleneck in the current pipeline is the greedy dispatch heuristic, not the forecast quality.

2. **Stochastic averaging costs PnL vs deterministic MIP.** The 3-scenario averaged dispatch
   (2090.13 EUR) underperforms the single-scenario MIP-MSE (2307.38 EUR) by 217.25 EUR total
   (−9.4%). Averaging schedules across q10/q50/q90 is more conservative than committing to the
   best single forecast, and in this experiment the q10/q90 scenarios pull the dispatch away from
   the q50-optimal schedule.

3. **MIP q50 is competitive with MIP MSE.** Only −84.91 EUR/3 folds difference. The pinball-loss
   q50 forecast is nearly as good as the MSE forecast for MIP dispatch purposes.

4. **The greedy heuristic is severely sub-optimal.** Mean greedy PnL is 383.99 EUR/fold vs
   769.13 EUR/fold for deterministic MIP — a 2.0x improvement from switching dispatch algorithms
   alone, even with identical forecast quality.

## Bug Found and Fixed

`prices_to_single_scenario()` used `np.arange(..., dtype="datetime64[h]")` which raises
`ValueError: arange requires both a start and a stop for NumPy datetime64 ranges` on recent
NumPy. Fixed to use `np.timedelta64` loop with a fixed base timestamp.
