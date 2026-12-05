# Experiment: forecast_error_analysis iter4 — spike indicator

- Run: 20260509_022955
- n_estimators: 300, horizon: 38h, n_folds: 10
- Locked baseline (XGBoost + rolling features): 2764.56 EUR (85.76%)
- Perfect PnL upper bound: 3210.39 EUR

## Model Summary

| Model | Total PnL | Capture % | Delta vs Locked | Mean WAPE |
| --- | --- | --- | --- | --- |
| XGB-residload168 | 2913.91 EUR | 90.76% | +149.35 EUR (+5.00%) | 24.43% |
| XGB-baseline(n=300,h=38) | 2893.76 EUR | 90.14% | +129.20 EUR (+4.38%) | 24.37% |
| XGB-spike-indicator(p20,lag168) | 2874.56 EUR | 89.54% | +110.00 EUR (+3.78%) | 24.36% |

## Per-fold detail

model_key  xgboost_baseline  xgboost_residload168  xgboost_spike_indicator  delta_xgboost_residload168  delta_xgboost_spike_indicator
fold_id                                                                                                                              
1                257.946556            253.443222               252.663222                   -4.503333                      -5.283333
2                319.800889            319.800889               319.800889                    0.000000                       0.000000
3                371.180778            371.180778               371.180778                    0.000000                       0.000000
4                199.988556            199.047444               199.047444                   -0.941111                      -0.941111
5                269.876000            269.880444               269.880444                    0.004444                       0.004444
6                127.875556            160.131778               131.817778                   32.256222                       3.942222
7                195.120667            195.560667               185.688000                    0.440000                      -9.432667
8                190.656889            190.656889               190.656889                    0.000000                       0.000000
9                348.156556            347.723222               347.339889                   -0.433333                      -0.816667
10               613.154778            606.481444               606.481444                   -6.673333                      -6.673333
