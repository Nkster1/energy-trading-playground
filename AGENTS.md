# AGENTS.md

Guidance for coding agents (Claude Code, Codex and others) working in this repository. `CLAUDE.md` imports this file.

## Commands

```bash
make install                 # python3.11 venv in .venv + requirements.txt
make test                    # pytest
make test-file FILE=tests/test_simple_battery_simulator.py
make lint                    # ruff check
make fix                     # ruff check --fix
make format                  # ruff format
.venv/bin/pyrefly check src/energy_trading tests   # type check (standard mode, Any allowed)

make benchmark               # canonical day-ahead benchmark, 12 months x 6 models, ~25-30 min on 9 workers
.venv/bin/python examples/run_benchmark.py --first-day 2025-03-28 --last-day 2025-04-01   # 30 s smoke run
make example                 # optimizer end to end on the local snapshot
make backtest                # walk-forward forecast + MIP dispatch PnL
make forecast-eval           # walk-forward forecast-only evaluation
make storage-demo
make portfolio-demo
make fetch-entsoe            # live ENTSO-E fetch, needs ENTSOE_API_KEY in env or .env
```

Line length is 120. Python 3.11 only. Set `JOBLIB_MULTIPROCESSING=0` if logistic-regression tests fail on semaphores in a sandbox. Pytest collects only `tests/` (`testpaths` in `pyproject.toml`); do not put `test_*.py` scripts anywhere else.

## Repository map

| Path | Contents |
|---|---|
| `src/energy_trading/types.py` | `BatterySpec`, `PriceTrajectory`, `OptimizationInput`. No internal imports. |
| `src/energy_trading/data/` | ENTSO-E fetch and parquet cache, `load_market_data` helpers |
| `src/energy_trading/forecast/` | `IForecaster`, `ForecastResult`, statistical / XGBoost / linear models, scenario generators, calibration |
| `src/energy_trading/optimization/` | MILP dispatch (`BatteryOptimizer`), non-anticipative stochastic and CVaR variants |
| `src/energy_trading/evaluation/` | `day_ahead_backtest` (canonical protocol), `greedy_pnl`, `mip_pnl`, `ForecastValidator`, point and probabilistic metrics |
| `src/energy_trading/merit_order/` | Experimental: supply stack, residual price curve, import/export layer, spike classifier and scenarios |
| `src/energy_trading/analysis/` | Generation profiles and capacity censoring diagnostics |
| `examples/` | Runnable demos and the walk-forward backtest |
| `experiments/` | One script per research iteration; results under `experiments/results/<name>/<timestamp>/` |
| `autoresearch/` | Prompts, direction files and research log for the agent-driven research loop |
| `docs/` | `benchmark.md` (canonical results), `methodology.md` (formulations), `architecture.md`, `experiment_log.md`, `research_notes/`, `design/` |
| `data/` | Local only, gitignored except `data/assumptions/`. Market snapshot at `data/market/`, NWP at `data/nwp/`, raw exports at `data/external/` |

## Architecture

The pipeline is forecast, then optimize, then evaluate:

```
ENTSO-E API -> RawDataCache -> data/market/*.parquet
  -> IForecaster.fit / predict -> ForecastResult -> .to_single() -> OptimizationInput
  -> BatteryOptimizer (PyOptInterface + HiGHS) -> OptimizationResult
  -> greedy_pnl / mip_pnl, scored at actual prices
```

Layers import downward only: `types.py` <- data <- forecast <- optimization <- evaluation <- scripts. The one exception is `data/output_storage.py`, which imports `OptimizationResult` to save optimizer runs. See `docs/architecture.md`.

Every forecaster implements `fit(train_df)` and `predict(horizon, covariates=None)` and returns a `ForecastResult` with point and optional quantile columns. Models that need covariates raise `ValueError` when none are passed. Future covariates are always passed explicitly, so a model never sees data from after the forecast origin.

`BatteryOptimizer` solves one MILP over all scenarios. One trajectory gives deterministic dispatch; several give scenario-averaged dispatch, and `two_stage=True` fixes the first hour across scenarios. A full-horizon linear stochastic MIP gives the same schedule as the mean-price deterministic MIP, so scenarios only change decisions with a risk term (`CVaRBatteryOptimizer`) or non-anticipativity.

`BatterySpec` is a frozen dataclass validated in `__post_init__`. Polars is the internal DataFrame format; pandas appears at API boundaries.

## Evaluation protocol

PnL at actual prices is the primary metric; WAPE and RMSE are secondary. The canonical benchmark is `make benchmark` (`examples/run_benchmark.py`, protocol in `src/energy_trading/evaluation/day_ahead_backtest.py`):

- One fold per delivery day D, Oct 2024 to Sep 2025, Europe/Berlin local days (23 to 25 hours).
- Forecast origin is D 00:00 local; models train on the 365 days before it. All prices before the origin are public at bid time. Lags of demand or generation must reach back at least 37 hours from every delivery hour.
- The MILP dispatches a 2 MWh / 1 MW, 90% round-trip battery on the forecast, starting empty and ending at least empty. The schedule is repriced at actual prices.
- Capture is the sum of realised PnL over the sum of oracle PnL (the same MILP on actual prices), with a 95% bootstrap interval over days. Model comparisons use paired daily differences.

Numbers from before 2026-12-05 (the 85.76% and 90.76% "capture" figures in `autoresearch/RESEARCH_LOG.md`) came from an evaluation with three bugs and are not comparable; see the 2026-12-05 entry in that log.

## Pitfalls found in this codebase

Each of these caused a wrong result or a wasted run in this repository.

- Check dispatch code against closed-form cases before trusting a PnL number. Flat prices must give 0 PnL from an empty battery, and the perfect-forecast MILP must beat every heuristic. `tests/test_dispatch_physics.py` holds these checks; extend it when touching an optimizer or a PnL function.
- The SOC balance must cover the last hour too (end-of-horizon SOC variable), and the end SOC must be at least the start SOC (`energy_neutral=True`). Otherwise the optimizer sells energy it never stored.
- Greedy heuristics must execute trades in time order and apply efficiency once per leg (`sqrt(round_trip)` each way).
- CVaR: the constraint and the objective must use the same form (both PnL or both loss). Sanity checks: `lambda_cvar=0` reproduces mean-price dispatch, the objective stays on the scale of the PnL, and a larger lambda lowers expected PnL while raising worst-case PnL. An objective near 1e8 means the VaR variable hit its bound.
- Information set: day-ahead prices up to D 00:00 local are public at bid time, but demand and generation actuals are not. `MLForecastXGBoostWithResidualLoad` looks up lags relative to the target hour, so `resid_lags=[24]` leaks D-1 afternoon actuals; use 168. Its predict falls back to the last known value when a lag timestamp is missing.
- Direct multi-step lags are anchored at the forecast origin. Seeing "the same hour yesterday" at horizon h needs lag `24 - h`, so keep the dense lag set `1..24` plus weekly lags. Encode hour and weekday as sin/cos.
- WAPE does not rank models by trading value. MSE-trained models compress price amplitude, and SARIMAX had lower WAPE than naive with far less PnL. Compare models on paired daily PnL differences, not on overlapping confidence intervals.
- Market data is UTC; `load_market_data` in `examples/walk_forward_common.py` strips the timezone, so `ds` is naive UTC. Delivery days must be built in Europe/Berlin time (23 and 25 hour days at DST changes). There are no hourly gaps after 2023-09; earlier data has a duplicate-timestamp problem around 2023-01-31.
- `cap_*` capacity columns are unreliable for every plant type except solar (generation often exceeds the reported capacity). Use absolute MW targets.
- Experiment scripts reference pinned result folders of earlier iterations (`experiments/results/<name>/<timestamp>/`) by relative path. Do not delete the newest run of an experiment or move scripts into subfolders without updating those paths.
- Piping a long run through `tail` or `grep` hides progress until it ends. Write the log to a file instead.

## Writing docs

README, `docs/` and experiment summaries are read by hiring managers and other people. Write plain prose: no em dashes, no bold labels on every list item, sentence-case headings, no "not X but Y" constructions, no one-line closers that restate a point. State each claim with its number and say how it was measured.

## Autoresearch

The research loop lives in `autoresearch/`. Entrypoints are `autoresearch/INVOKE.md` (Claude) and `autoresearch/CODEX_INVOKE.md` (Codex). Persistent state:

- `autoresearch/autoresearch.md`: process rules and locked baselines
- `autoresearch/DIRECTIONS_INDEX.md`: direction priority and status
- `autoresearch/RESEARCH_LOG.md`: one entry per completed iteration, newest first
- `autoresearch/directions/*.md`: plan and results per direction

Do not start an autoresearch iteration during setup, inspection or prompt editing. Run one only when the user asks for it.

## Secrets

The ENTSO-E API key comes from `ENTSOE_API_KEY`. A local `.env` is supported and gitignored; `.env.example` stays committed without real keys.
