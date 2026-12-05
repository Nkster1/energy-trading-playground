# Experiment: uncertainty_modelling iter3 — quantile trading strategies

- Run: 20260509_031520
- n_estimators: 300, horizon: 38h, n_folds: 10
- Locked baseline (XGBoost + rolling features): 2764.56 EUR (85.76%)
- Perfect PnL upper bound: 3210.39 EUR

## Strategies

1. **Point forecast (MSE)**: standard XGBoost MSE — replicate locked baseline
2. **Q50 trading**: MLForecastXGBoostMultiQuantile(q10/q50/q90), use q50 as point forecast
3. **Conservative quantile trading**: charge on lowest q10 hours, discharge on highest q90 hours

## Model Summary

| Model | Total PnL | Capture % | Delta vs Locked | Mean/Fold |
| --- | --- | --- | --- | --- |
| XGB-point(MSE,n=300) | 2893.76 EUR | 90.14% | +129.20 EUR (+4.38%) | 289.38 +/- 137.43 EUR |
| XGB-multiquantile-q50(n=300) | 2846.93 EUR | 88.68% | +82.37 EUR (+2.92%) | 284.69 +/- 134.12 EUR |
| XGB-multiquantile-conservative(q10↓,q90↑,n=300) | 2741.55 EUR | 85.40% | -23.01 EUR (-0.36%) | 274.15 +/- 140.70 EUR |

## Per-fold PnL

model_key  conservative_quantile  point_forecast  q50_trading
fold_id                                                      
1                     258.623222      257.946556   231.828556
2                     324.543111      319.800889   319.800889
3                     365.411778      371.180778   371.180778
4                     199.047444      199.988556   199.988556
5                     143.244889      269.876000   269.880444
6                     131.817778      127.875556   156.189556
7                     198.944667      195.120667   173.818444
8                     176.474667      190.656889   190.656889
9                     347.723222      348.156556   327.104222
10                    595.718111      613.154778   606.481444

