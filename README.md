# Energy Trading

[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/energy-trading.svg)](https://pypi.org/project/energy-trading)

A Python library for battery energy arbitrage on European day-ahead electricity markets. It implements a **forecast → optimize → evaluate** pipeline: price forecasts drive a MIP battery dispatch optimizer, and realized PnL on actual prices is the primary evaluation metric.

## Walk-forward backtest

`examples/run_walk_forward_backtest.py` evaluates forecasting models in a rolling-window setup. Each fold trains on a fixed lookback window, forecasts the next 24 hours, solves the battery dispatch MIP on those forecasts, and reprices the resulting charge/discharge schedule against actual market prices.

```bash
# Run with default settings (365-day train window, 14-day backtest, 2 MWh / 1 MW battery)
.venv/bin/python examples/run_walk_forward_backtest.py

# Ablation: compare XGBoost loss variants
.venv/bin/python examples/run_walk_forward_backtest.py \
  --models seasonal_naive,xgboost,xgboost_quantile,xgboost_tailweight,xgboost_combined,perfect \
  --backtest-days 14

# All options
.venv/bin/python examples/run_walk_forward_backtest.py --help
```

Results are written to `data/walk_forward_backtest/<timestamp>/`:

| File | Contents |
|---|---|
| `model_metrics.csv` | Per-model aggregate: total MIP PnL, WAPE, RMSE, fit time |
| `fold_metrics.csv` | Per-fold per-model: all metrics and MIP solve diagnostics |
| `forecasts.csv` | Per-hour predicted vs actual prices for every fold and model |
| `cumulative_pnl.png` | Cumulative MIP PnL over the backtest window |
| `forecast_vs_actual_sample.png` | Forecast vs actual for the final fold |
| `model_metric_comparison.png` | Bar charts: total PnL and mean WAPE per model |

### Example results

14-fold backtest, 90-day train window, 2 MWh / 1 MW battery, DE/LU day-ahead prices (Sep 2025):

| Model | MIP PnL (EUR) | vs Seasonal Naive | WAPE | RMSE |
|---|---|---|---|---|
| PerfectForecast (oracle) | 7 091 | +233 | 0.0% | 0.0 |
| **SeasonalNaive** | **6 859** | — | 36.1% | 39.1 |
| XGBoost | 6 689 | −169 | 29.6% | 33.4 |
| MSTL | 6 019 | −840 | 34.1% | 36.5 |
| SARIMAX | 2 386 | −4 473 | 42.2% | 47.2 |

> **PerfectForecast** is an oracle upper bound — it sees actual prices at decision time and is not deployable.

**Cumulative MIP PnL**

![Cumulative PnL](docs/backtest_sep_29/cumulative_pnl.png)

**Forecast vs actual — final fold (2025-09-30)**

![Forecast vs actual](docs/backtest_sep_29/forecast_vs_actual_sample.png)

**Model comparison**

![Model comparison](docs/backtest_sep_29/model_metric_comparison.png)

### Key design notes

- **PnL is the primary metric.** Better WAPE does not imply better PnL. SARIMAX achieves lower WAPE than SeasonalNaive on many folds but earns less than a third of the PnL because its rank correlation with actual prices is near zero — it cannot distinguish cheap from expensive hours.
- **MIP PnL vs greedy PnL.** Both are reported. MIP PnL (the default `pnl_eur` column) uses the full battery optimizer with efficiency losses; greedy PnL uses a simpler charge-cheapest/discharge-most-expensive heuristic. They are correlated but not identical.
- **XGBoost lag design.** The default lag set `[1..24, 48, 72, 96, 120, 144, 168, 192]` densely covers the daily cycle. In Direct Multi-Step (DMS), to see "same hour yesterday" for horizon `h` you need `lag-(24-h)`, not `lag-24`. With only `[1,2,3,24,168]` the model cannot distinguish within-day price structure and produces inverted rankings.

## Installation

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## License

`energy-trading` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
