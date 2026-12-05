# Spike Iter 02 — Scenario Generator + Calibration Refinement

**Date:** 2026-05-10T14:15:02.020560+00:00
**Results dir:** experiments/results/spike_iter02_scenario_generator/20260510_141441

## Configuration
- N_SCENARIOS: 20
- Persistence gamma: 1.5
- Rolling window: 2160 hours (90 days)
- Threshold quantile: 90%
- Folds: 10 walk-forward, spaced 38 days
- Valid folds (with spikes in test window): 8
- Features: ['residual_demand_da', 'wind_speed_100m_da', 'cloudcover_da', 'sin_hour', 'cos_hour', 'sin_doy', 'cos_doy', 'dow_sin', 'dow_cos', 'residual_demand_rolling7d_da']

## Calibration Improvement (XGB raw vs isotonic)

| Metric | XGB raw | XGB isotonic | Improvement |
|---|---|---|---|
| Mean Brier score | 0.1273 | 0.0507 | +0.0766 |

## Scenario Quality Metrics

| Metric | Mean across folds | Target |
|---|---|---|
| Spike coverage | 0.917 | > 0.60 |
| False positive rate | 0.210 | < 0.25 |
| Mean scenarios per spike hour | 6.43 | N/A |

## Fold-Level Metrics

| Fold | Train | Spikes/N | θ (EUR/MWh) | Brier_raw | Brier_cal | Brier_imp | Coverage | FPR | Scen/spike |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 50,039 | 5/38 | 125.0 | 0.2227 | 0.0907 | 0.1321 | 1.0000 | 0.3318 | 9.0000 |
| 2 | 50,951 | 5/38 | 126.0 | 0.1953 | 0.0797 | 0.1155 | 1.0000 | 0.4015 | 8.6000 |
| 3 | 51,863 | 0/38 | 140.6 | NaN | NaN | NaN | NaN | NaN | NaN |
| 4 | 52,775 | 3/38 | 150.1 | 0.0581 | 0.0697 | -0.0116 | 0.3333 | 0.0943 | 1.3333 |
| 5 | 53,687 | 1/38 | 164.9 | 0.0337 | 0.0217 | 0.0120 | 1.0000 | 0.0797 | 1.0000 |
| 6 | 54,599 | 1/38 | 162.6 | 0.1474 | 0.0251 | 0.1223 | 1.0000 | 0.1324 | 7.0000 |
| 7 | 55,511 | 0/38 | 155.8 | NaN | NaN | NaN | NaN | NaN | NaN |
| 8 | 56,423 | 2/38 | 134.1 | 0.0600 | 0.0336 | 0.0264 | 1.0000 | 0.0917 | 6.0000 |
| 9 | 57,335 | 2/38 | 122.7 | 0.1838 | 0.0586 | 0.1252 | 1.0000 | 0.2958 | 9.5000 |
| 10 | 58,247 | 1/38 | 117.8 | 0.1172 | 0.0265 | 0.0907 | 1.0000 | 0.2527 | 9.0000 |

## Stop Condition
Stop condition NOT triggered — spike coverage adequate for iter 3 CVaR ablation.

## Dispatch Differentiation Test
Det MIP obj=661.4980 EUR | Stoch(λ=0) obj=661.4980 EUR | |diff|=0.0000 | Equivalence confirmed: True | Schedules identical: True
Actual PnL — det: 224.69 EUR | stoch: 224.69 EUR
Scenario PnL: E[PnL]=661.50 EUR | CVaR(0.9)=12.33 EUR

## Plots Saved
  - plots/calibration_before_after_isotonic.png
  - plots/scenario_fan_best_fold.png
  - plots/scenario_fan_median_fold.png
  - plots/scenario_fan_worst_fold.png
  - plots/spike_coverage_by_fold.png
  - plots/scenario_price_distribution.png
  - plots/spike_hour_scenarios_closeup.png
  - plots/mean_scenarios_per_spike_hour.png
  - plots/dispatch_differentiation_test.png
  - plots/cvar_preview_scenario_pnl_distribution.png
