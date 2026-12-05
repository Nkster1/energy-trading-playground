# Walk-Forward Backtest Summary

- Data: `DE_LU_market_data_20150101_20251001.parquet`
- Models: `xgboost_mad, seasonal_naive, perfect`
- Train window: 365 days
- Backtest window: 14 days
- Horizon: 24 hours
- Step: 24 hours
- Battery: 2.0 MWh / 1.0 MW
- Degradation cost: 0.0 EUR/MWh cycled

## Model Ranking

| Model | MIP PnL | Greedy PnL | PnL vs SN | WAPE | RMSE | Fit Time | MIP Time | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| perfect | 7091.47 | 3414.84 | 232.67 | 0.00 | 0.00 | 0.00 | 0.010 | 0 |
| seasonal_naive | 6858.80 | 3205.89 | 0.00 | 36.09 | 39.10 | 0.00 | 0.010 | 0 |
| xgboost_mad | 6613.26 | 3039.44 | -245.55 | 22.88 | 28.65 | 14.71 | 0.010 | 0 |

## Notes

- `PerfectForecast(oracle)` is an upper-bound benchmark, not a deployable model.
- Primary PnL is MIP-realized PnL: forecasted prices optimize dispatch; actual prices reprice the resulting schedule.
- Greedy PnL is also stored in `fold_metrics.csv` and `model_metrics.csv` as a simpler comparison metric.
- Better forecast accuracy does not always imply better trading PnL, so both views are reported.
