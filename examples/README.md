# Examples

Run examples from the repository root with the local virtual environment:

```bash
make install
```

For plotting examples in headless or sandboxed environments, use the non-interactive Matplotlib backend:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/mpl .venv/bin/python examples/run_optimization_e2e.py
```

Equivalent shorthand:

```bash
make example
make forecast-eval
make backtest
make storage-demo
make portfolio-demo
```

## Local Optimization

- `run_optimization_e2e.py`: loads the local DE/LU market-data snapshot, creates a perfect-forecast trajectory, runs both optimizers, and prints performance/economic diagnostics.
- `run_optimization_with_storage.py`: runs the optimizer, saves structured CSV outputs under `data/<run_id>/`, reloads them, and generates CSV-backed plots.
- `run_forecast_evaluation.py`: runs walk-forward forecast-only evaluation, scores point and residual-bootstrap probabilistic forecasts, and writes descriptive plots under `data/forecast_evaluation/<run_id>/`.
- `run_walk_forward_backtest.py`: compares Seasonal Naive, MSTL, SARIMAX, XGBoost, and an oracle benchmark over rolling daily folds, then writes forecast metrics, MIP dispatch PnL, greedy battery PnL, plots, and a Markdown summary under `data/walk_forward_backtest/<run_id>/`.
- `demo_complete_system.py`: larger multi-battery portfolio demo that writes portfolio CSVs and PNG dashboards.
- `generate_simple_plots.py`: regenerates the core analysis PNGs from the e2e optimization output.
- `generate_analysis_plots.py`: extended plotting wrapper with optimizer comparison and dashboard plots.

## ENTSO-E Fetch

- `fetch_entsoe_raw_data.py`: live ENTSO-E API example that fetches generation, demand, prices, and capacity data, then writes local parquet/CSV snapshots.

The fetch script reads `ENTSOE_API_KEY` from the environment or local `.env` file. Create `.env` from `.env.example` and keep real keys out of git.

```bash
make fetch-entsoe
```

Walk-forward backtest:

```bash
make backtest
```
