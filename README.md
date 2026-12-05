# Battery arbitrage on the German day-ahead market

This repository forecasts hourly DE-LU day-ahead electricity prices, plans a battery schedule on
the forecast with a mixed-integer program, and pays that schedule at the prices that actually
cleared. A forecast is judged by how much of the perfect-foresight arbitrage profit it earns; WAPE
and RMSE are reported alongside.

## Main result

On 365 delivery days (October 2024 to September 2025), a 2 MWh / 1 MW battery with 90% round-trip
efficiency earns 96,962 EUR with perfect foresight. Dispatching on a similar-day naive forecast
(last week's prices on Monday, Saturday and Sunday, yesterday's prices otherwise) earns 88.9% of
that, and none of the six other models I tested earns more.

![Paired daily PnL difference against the similar-day naive forecast](docs/figures/benchmark/paired_differences.png)

| Model | Capture (95% CI) | vs naive, EUR/day (95% CI) | RMSE (EUR/MWh) |
|---|---|---|---|
| Similar-day naive | 88.9% (87.3 to 90.5) | baseline | 38.0 |
| XGBoost | 87.7% (85.3 to 89.7) | -3.4 (-9.7 to +2.1) | 28.3 |
| XGBoost + residual load | 87.1% (84.7 to 89.2) | -4.9 (-11.4 to +0.6) | 28.5 |
| MSTL | 85.3% (83.1 to 87.4) | -9.6 (-15.0 to -4.5) | 34.6 |

XGBoost has a quarter less RMSE than the naive forecast and still earns slightly less. A two-hour
battery only needs to know which few hours of the day are cheapest and which are dearest, and last
week's or yesterday's prices usually get that order right.

The gap opens in winter. From March to October the two are level (93.0% for XGBoost, 92.2% for the
naive forecast), but from November to February XGBoost falls to 71.8% against 79.2%. Those are
the months where a better model has room to earn more.

How the schedule is built matters more than which of these forecasts feeds it. On the same naive
forecast, a greedy rule that charges in the cheapest third of hours and discharges in the dearest
third captures 54.0%, against 88.9% for the MILP.

The full table, protocol and figures are in [docs/benchmark.md](docs/benchmark.md).

## Bugs found in the earlier evaluation

An earlier version of this repository reported 90.76% capture for XGBoost with a residual-load
feature. When I tested the dispatch code on cases with a known answer, three bugs turned up, and
every PnL number had gone through at least one of them:

1. The state-of-charge balance skipped the last hour, and each day started half full. On flat
   prices, where the correct PnL is zero, the optimizer reported 50 to 97 EUR.
2. The greedy simulator executed all charges before all discharges regardless of time, so it could
   sell energy before buying it, and it charged the full round-trip loss on both legs.
3. A sign error in the CVaR objective made the risk-averse optimizer return an empty schedule for
   any positive risk weight, so the earlier finding that CVaR "over-hedges" was an artefact.

Each fix has a test in [`tests/test_dispatch_physics.py`](tests/test_dispatch_physics.py). Flat
prices must earn nothing, a perfect forecast must beat every heuristic, and a larger CVaR weight
must lower expected PnL while raising the worst case.

The old evaluation also used 10 folds of 38 hours starting at 10:00 UTC on the day before
delivery, so 12 or 13 hours of each fold had already cleared at bid time. The per-day protocol in
`src/energy_trading/evaluation/day_ahead_backtest.py` replaces it. The 2026-12-05 entry in
[`autoresearch/RESEARCH_LOG.md`](autoresearch/RESEARCH_LOG.md) has the details.

## How it works

```
ENTSO-E API -> parquet snapshot (prices, load, generation by type, capacity)
  -> forecaster.fit(365 days before origin) -> predict(next delivery day)
  -> BatteryOptimizer: MILP over the day, PyOptInterface + HiGHS
  -> schedule repriced at actual prices -> realised PnL, oracle PnL, capture
```

- Forecasters (`src/energy_trading/forecast/`) share one interface, `fit(train_df)` and
  `predict(horizon, covariates)`. They include seasonal and similar-day naive, MSTL, SARIMAX,
  direct multi-step XGBoost with point, quantile and tail-weighted losses, and scenario generators.
- Optimizers (`src/energy_trading/optimization/`) cover deterministic dispatch, non-anticipative
  stochastic dispatch over price scenarios, and a CVaR variant. With a linear objective the
  stochastic program returns the same schedule as deterministic dispatch on the mean price (a test
  checks this), so price scenarios only change decisions once a risk term is added.
- The benchmark (`src/energy_trading/evaluation/day_ahead_backtest.py`) builds delivery days in
  Europe/Berlin time (23 and 25 hours on DST days), trains only on data before the origin, and
  reports bootstrap intervals and paired daily differences.
- `src/energy_trading/merit_order/` is experimental work towards a fundamental price model (supply
  stack, residual-load price curves, cross-border flows, a spike classifier). The benchmark does not
  use it yet.

The formulations are written out in [docs/methodology.md](docs/methodology.md) and the code layout
in [docs/architecture.md](docs/architecture.md).

## Running it

Python 3.11. Market data is not committed. Fetching it needs a free ENTSO-E Transparency Platform
API key.

```bash
make install                      # .venv with requirements.txt
make test                         # about 300 tests, 1 to 2 minutes

cp .env.example .env              # then set ENTSOE_API_KEY
make fetch-entsoe                 # writes data/market/DE_LU_market_data_20150101_20251001.parquet

.venv/bin/python examples/run_benchmark.py --first-day 2025-03-28 --last-day 2025-04-01   # 30 s smoke run
make benchmark                    # full year, all models, about 25 minutes on 9 cores
.venv/bin/python examples/plot_benchmark.py data/benchmark/<run>
```

## Repository layout

| Path | Contents |
|---|---|
| `src/energy_trading/` | The library: data access, forecasters, optimizers, evaluation, merit-order experiments |
| `tests/` | Unit tests, including the dispatch sanity checks and the benchmark protocol |
| `examples/` | The benchmark runner and plots, the older walk-forward backtest, demos |
| `experiments/` | One script per research iteration, with short result summaries under `experiments/results/` |
| `docs/` | Benchmark write-up, methodology, architecture, research history and notes |
| `autoresearch/` | Prompts, research directions and the log for the agent-driven research loop |

## How the research was done

Most experiments in `experiments/` were run by coding agents (Claude Code and Codex) in a loop
defined in [`autoresearch/`](autoresearch/). Each iteration picks a direction from
`DIRECTIONS_INDEX.md`, writes one script, runs it, and logs the result in `RESEARCH_LOG.md` as a
delta against a locked baseline. The agents built the merit-order model and the weather and spike
work this way. They also measured every gain with the buggy evaluation, and no iteration caught
the bugs, so the loop now has to pass the dispatch tests and use the per-day protocol.
[`AGENTS.md`](AGENTS.md) lists the rules and pitfalls the agents work under, and
[docs/findings.md](docs/findings.md) summarises each research direction and which of its results
still stand.

## Limitations

- One market, one year and one battery size. A longer-duration battery depends on the ranking of
  more hours and might separate the models more.
- Hourly prices only. The day-ahead market has cleared in 15-minute periods since 1 October 2025.
- The battery is a price taker with perfect execution. There are no bid curves, fees, degradation
  costs, imbalance settlement or intraday trading.
- The XGBoost configuration was carried over from the earlier research and not re-tuned for the
  new protocol.

## License

MIT, see [LICENSE.txt](LICENSE.txt).
