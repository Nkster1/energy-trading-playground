# Experiment: forecast_error_analysis iter3 — residual load lag-168 only, n=300

- Run: 20260509_021621
- Data: DE_LU_market_data_20150101_20251001.parquet
- n_estimators: 300
- Train: 365 days, Horizon: 38h, n_folds: 10
- Fold spacing: 19 days, forecast_hour: 10
- Battery: 2.0 MWh / 1.0 MW
- Evaluation: greedy PnL (simulated_trading_pnl, percentiles=0.33)

## Comparison vs Locked Baseline

- Locked baseline (XGBoost + rolling features): 2764.56 EUR (85.76%)
- Perfect PnL upper bound: 3210.39 EUR

## Model Summary

| Model | Total Greedy PnL | Capture % | Delta vs Baseline | Mean WAPE |
| --- | --- | --- | --- | --- |
| XGB-residload168(n=300,h=38) | 2913.91 EUR | 90.76% | +149.35 EUR (+5.00%) | 24.43% |
| XGB-baseline(n=300,h=38) | 2893.76 EUR | 90.14% | +129.20 EUR (+4.38%) | 24.37% |

## Per-fold delta (residload168 - baseline)

| Fold | Baseline | Residload-168 | Delta |
| --- | --- | --- | --- |
| 1 | 257.95 | 253.44 | -4.50 |
| 2 | 319.80 | 319.80 | +0.00 |
| 3 | 371.18 | 371.18 | +0.00 |
| 4 | 199.99 | 199.05 | -0.94 |
| 5 | 269.88 | 269.88 | +0.00 |
| 6 | 127.88 | 160.13 | +32.26 |
| 7 | 195.12 | 195.56 | +0.44 |
| 8 | 190.66 | 190.66 | +0.00 |
| 9 | 348.16 | 347.72 | -0.43 |
| 10 | 613.15 | 606.48 | -6.67 |
