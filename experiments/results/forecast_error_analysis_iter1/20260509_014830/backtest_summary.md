# Walk-Forward Backtest Summary

- Data: `../DE_LU_market_data_20150101_20251001.parquet`
- Models: `xgboost_physics, xgboost, perfect, seasonal_naive`
- Train window: 365 days
- Backtest window: 174 days
- Horizon: 24 hours
- Step: 456 hours
- Battery: 2.0 MWh / 1.0 MW
- Degradation cost: 0.0 EUR/MWh cycled

## Model Ranking

| Model | MIP PnL | Greedy PnL | PnL vs SN | WAPE | RMSE | Fit Time | MIP Time | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| perfect | 4987.87 | 2502.28 | 176.45 | 0.00 | 0.00 | 0.00 | 0.011 | 0 |
| xgboost | 4830.76 | 2332.27 | 19.34 | 24.01 | 24.84 | 1.99 | 0.010 | 0 |
| seasonal_naive | 4811.42 | 2293.40 | 0.00 | 26.17 | 26.94 | 0.00 | 0.009 | 0 |
| xgboost_physics | 4764.46 | 2303.78 | -46.96 | 22.12 | 23.19 | 2.10 | 0.010 | 0 |

## Notes

- `PerfectForecast(oracle)` is an upper-bound benchmark, not a deployable model.
- Primary PnL is MIP-realized PnL: forecasted prices optimize dispatch; actual prices reprice the resulting schedule.
- Greedy PnL is also stored in `fold_metrics.csv` and `model_metrics.csv` as a simpler comparison metric.
- Better forecast accuracy does not always imply better trading PnL, so both views are reported.
