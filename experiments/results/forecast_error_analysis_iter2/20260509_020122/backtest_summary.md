# Experiment: forecast_error_analysis iter2 — residual load feature

- Run: 20260509_020122
- Data: DE_LU_market_data_20150101_20251001.parquet
- Train: 365 days, Horizon: 24h, Step: 456h, n_folds: 10
- Battery: 2.0 MWh / 1.0 MW

## Model Summary

| Model | Total MIP PnL | Capture % | Mean WAPE |
| --- | --- | --- | --- |
| XGB-plain | 4830.76 EUR | 96.85% | 24.01% |
| XGB-residload | 4827.27 EUR | 96.78% | 23.74% |

## Per-fold delta (residload - plain)

| Fold | XGB-plain | XGB-residload | Delta |
| --- | --- | --- | --- |
| 1 | 517.14 | 518.24 | +1.10 |
| 2 | 523.09 | 523.81 | +0.72 |
| 3 | 473.74 | 473.55 | -0.19 |
| 4 | 347.48 | 362.19 | +14.71 |
| 5 | 673.21 | 675.71 | +2.51 |
| 6 | 352.05 | 344.61 | -7.45 |
| 7 | 387.04 | 387.04 | +0.00 |
| 8 | 290.04 | 278.24 | -11.80 |
| 9 | 867.13 | 865.55 | -1.58 |
| 10 | 399.84 | 398.32 | -1.52 |
