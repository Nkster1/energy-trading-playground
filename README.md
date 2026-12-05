# Forecast, optimise, evaluate: battery arbitrage on the German day-ahead market

A battery that trades the DE-LU day-ahead auction has to commit to an hourly schedule before it
knows the prices. This repository builds the whole chain for that decision: probabilistic price
forecasts, a mixed-integer dispatch model, stochastic and risk-averse variants of it, and a
backtest that scores each forecast by the money a battery makes when it trades on it.

Over one year of daily refits, none of the forecasting models tested here makes more money than a
naive forecast that copies prices from a similar earlier day. XGBoost has 25% lower RMSE and is
statistically indistinguishable from it in profit. The rest of this page explains why, and what the
result implies for where to spend modelling effort.

## The decision problem

Each day the battery chooses charge $u_h$ and discharge $v_h$ for every hour $h$ of the next day
from a price forecast $\hat p$. With state of charge $e_h$, per-leg efficiencies
$\eta^+ = \eta^- = \sqrt{0.9}$ and a binary $\delta_h$ that forbids charging and discharging in the
same hour:

$$
\begin{aligned}
\max_{u,v,e,\delta}\quad & \sum_{h=0}^{H-1} \hat p_h\,(v_h - u_h) \\
\text{s.t.}\quad & e_{h+1} = e_h + \eta^+ u_h - v_h/\eta^-, \qquad h = 0,\dots,H-1 \\
& E_{\min} \le e_h \le E_{\max}, \qquad e_0 = E_0, \qquad e_H \ge E_0 \\
& 0 \le u_h \le \bar P\,\delta_h, \qquad 0 \le v_h \le \bar P\,(1-\delta_h), \qquad \delta_h \in \{0,1\}
\end{aligned}
$$

The schedule is then paid at the cleared prices $p^{\ast}$, giving realised PnL
$\Pi = \sum_h p^{\ast}_h (v_h - u_h)$. The same program solved on $p^{\ast}$ gives the oracle PnL $\Pi^{\ast}$,
and a model's capture is $\sum_d \Pi_d / \sum_d \Pi^{\ast}_d$ over all days $d$. The model is solved with
HiGHS through PyOptInterface; formulations for the stochastic and CVaR variants are in
[docs/methodology.md](docs/methodology.md).

## Main result

The benchmark covers 365 days (October 2024 to September 2025) for a 2 MWh / 1 MW battery with 90%
round-trip efficiency. Every model is refit each day on the 365 days before the forecast origin.
Perfect foresight earns 96,962 EUR over the year.

![Paired daily PnL difference against the similar-day naive forecast](docs/figures/benchmark/paired_differences.png)

| Model | Capture (95% CI) | vs naive, EUR/day (95% CI) | RMSE (EUR/MWh) | Spearman |
|---|---|---|---|---|
| Similar-day naive | 88.9% (87.3 to 90.5) | baseline | 38.0 | 0.79 |
| XGBoost, direct multi-step | 87.7% (85.3 to 89.7) | -3.4 (-9.7 to +2.1) | 28.3 | 0.82 |
| Last week's prices | 87.4% (85.5 to 89.2) | -4.1 (-8.1 to -0.4) | 45.1 | 0.78 |
| XGBoost + residual load | 87.1% (84.7 to 89.2) | -4.9 (-11.4 to +0.6) | 28.5 | 0.82 |
| MSTL | 85.3% (83.1 to 87.4) | -9.6 (-15.0 to -4.5) | 34.6 | 0.77 |
| XGBoost, quantile 0.8 + tail weights | 83.9% (81.5 to 86.2) | -13.3 (-19.8 to -7.2) | 35.8 | 0.80 |

The similar-day naive forecast uses last week's prices on Monday, Saturday and Sunday and
yesterday's prices otherwise, the standard benchmark in the electricity price forecasting
literature. The full table, protocol and figures are in [docs/benchmark.md](docs/benchmark.md).

## What the year of data says

### Forecast accuracy and decision quality disagree

XGBoost beats the naive forecast on RMSE, WAPE and rank correlation, and still earns 3.4 EUR/day
less. The dispatch of a two-hour battery depends on a few order statistics of the price vector:
which two or three hours are cheapest and which are dearest, and whether their spread covers the
10% round-trip loss. Squared-error training rewards getting the level of every hour right and
tends to pull the extremes towards the mean, and the extremes are what the optimiser acts on. This
is the usual argument for decision-focused learning, which trains the forecast on the optimiser's
regret, and the result here fits it.

The optimiser matters more than the choice between these forecasts. On the same naive forecast, a greedy rule that
charges in the cheapest third of hours and discharges in the dearest third captures 54.0%; the
MILP captures 88.9%.

### Where the remaining money is

The naive forecast leaves 10,737 EUR of the oracle's 96,962 EUR on the table. That loss is spread
out: the worst 10 days account for 17% of it and the worst 37 days (10% of the year) for 41%. If an
oracle told us each morning whether the naive forecast or XGBoost would do better, capture would
rise from 88.9% to 92.9%. That is the ceiling for any forecast-combination scheme between these two.

The loss is seasonal. From March to October XGBoost and the naive forecast are level (93.0% and
92.2%); from November to February XGBoost drops to 71.8% against 79.2%.

![Capture by month](docs/figures/benchmark/monthly_capture.png)

### When a stochastic program is worth solving

The repository solves scenario-based stochastic programs, but under the day-ahead setup above they
cannot beat a deterministic solve on the mean forecast. The schedule $x = (u, v)$ is committed
before prices are known, the feasible set $X$ does not depend on prices, and PnL is linear in $p$,
so

$$
\arg\max_{x \in X} \mathbb{E}\big[p^\top A x\big] = \arg\max_{x \in X} \mathbb{E}[p]^\top A x .
$$

The value of the stochastic solution is zero by construction, and a test checks the equivalence
numerically. Scenarios change the decision only when one of these assumptions breaks: a risk
measure (CVaR, implemented in the Rockafellar-Uryasev linear form), recourse in a later market
(intraday trading after the day-ahead auction), or a decision that depends on the realised price
(a bid curve). The scenario generators are a residual block bootstrap and an inverse-CDF sampler
on quantile forecasts that draws whole historical rank vectors, an empirical copula that keeps the
cross-hour dependence of forecast errors.

## How the evaluation is built

A trading backtest is easy to get subtly wrong. The protocol in
`src/energy_trading/evaluation/day_ahead_backtest.py` is built around what is known at bid time and
around comparisons that hold up statistically.

- Information set. The forecast origin is local midnight before the day being traded. Bids close
  at 12:00 the day before, when every earlier day-ahead price is public but demand and generation
  are only known up to the morning. Fundamental features are therefore lagged at least 37 hours.
  A residual-load lag of 24 hours, which looks harmless, would leak the previous afternoon's
  actuals.
- Calendar. Days are Europe/Berlin calendar days, so the backtest handles 23-hour and 25-hour days
  at the clock changes. The data is stored in UTC.
- Inference. The oracle's daily PnL varies far more between days than models differ from each
  other, so capture intervals overlap even when one model is clearly worse. Model comparisons
  therefore use a paired bootstrap of daily PnL differences. For example, last week's prices and
  the similar-day forecast have overlapping capture intervals (85.5 to 89.2% and 87.3 to 90.5%),
  but the paired difference of -4.1 EUR/day has an interval of -8.1 to -0.4.
- Dispatch checks. The tests pin every optimiser and PnL function to cases with a known answer
  (`tests/test_dispatch_physics.py` and the optimiser tests). Flat prices must earn nothing from an
  empty battery, and a perfect forecast must beat every heuristic. The stochastic program must
  match mean-price dispatch, CVaR with zero weight must match the risk-neutral model, and a larger
  CVaR weight must lower expected PnL while raising the worst case.

## Fundamental price modelling (experimental)

`src/energy_trading/merit_order/` approaches the price from the supply side: forecast demand and
renewable output, then map residual demand to a price through the merit order.

- A censoring diagnostic for generation data. For dispatchable plants we observe dispatch, not
  available capacity, which shows up as utilisation that rises with price. Reported capacity turned
  out to be unreliable for every technology except solar, so the component models predict absolute
  MW.
- Residual-demand price curves conditioned on the calendar quarter, an explicit supply stack, and a
  layer for signed cross-border net positions from ENTSO-E.
- Weather features from Open-Meteo forecasts, which cut the WAPE of onshore wind forecasts by 23.6
  points and offshore by 41.5 points.
- A classifier for price spikes relative to a rolling 90-day p90 threshold (XGBoost, AUROC 0.964,
  average precision 0.736). Isotonic calibration lowers its Brier score from 0.127 to 0.051. A
  scenario generator turns its probabilities into spike paths with persistence across hours.

As a price forecast the supply-side model does not yet compete with direct models. The components
are useful for explaining prices and for generating scenarios with realistic tails.

## How the research was run

Most experiments in `experiments/` were run by coding agents (Claude Code and Codex) in a loop
defined in [`autoresearch/`](autoresearch/). Each iteration takes a direction from a ranked
backlog, writes one script, runs it, and logs the result against a locked baseline in
`RESEARCH_LOG.md`. [`AGENTS.md`](AGENTS.md) holds the rules and the pitfalls found along the way,
and [docs/findings.md](docs/findings.md) summarises each direction.

## Next steps

The benchmark bounds what better day-ahead forecasting can earn: about 11% of oracle PnL in total,
of which a forecast combination could recover at most 4 points. The larger opportunity is in the
decisions the current setup leaves out.

1. Move to 15-minute resolution (the day-ahead auction has cleared in quarter hours since 1 October
   2025) and add the intraday auctions as a second stage. Day-ahead position first, intraday
   re-optimisation as forecasts update: a two-stage stochastic program in which scenarios do change
   the decision, because the intraday stage is recourse.
2. Train the forecast on dispatch regret, or learn a daily combination of the naive forecast and
   XGBoost. The hindsight ceiling for the combination is 92.9% capture.
3. Replace the fixed day-ahead schedule with price-dependent bid curves derived from scenarios, and
   run the CVaR variant on the benchmark with scenarios from the spike model.
4. Repeat the benchmark for a four-hour battery, which depends on the ranking of more hours and
   may separate the models more.

## Running it

Python 3.11. Market data is not committed; fetching it needs a free ENTSO-E Transparency Platform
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
| `src/energy_trading/forecast/` | Common forecaster interface; naive, MSTL, SARIMAX, Ridge, random forest and direct multi-step XGBoost (point and quantile); scenario generators and residual calibration |
| `src/energy_trading/optimization/` | Deterministic MILP, non-anticipative stochastic program, CVaR |
| `src/energy_trading/evaluation/` | Day-ahead backtest, PnL functions, bootstrap statistics, forecast metrics |
| `src/energy_trading/merit_order/` | Supply stack, residual-demand price curves, cross-border flows, weather features, spike model |
| `src/energy_trading/data/` | ENTSO-E download, cache and loaders |
| `tests/` | About 300 unit tests, including the dispatch checks and the backtest protocol |
| `examples/` | Benchmark runner and figures, demos |
| `experiments/` | One script per research iteration with short result summaries |
| `docs/` | Benchmark write-up, methodology, architecture, research notes |
| `autoresearch/` | Prompts, research directions and log for the agent loop |

## Limitations

- One market, one year and one battery size.
- Hourly prices only.
- The battery is a price taker with perfect execution: no bid curves, fees, degradation costs,
  imbalance settlement or intraday trading.
- The XGBoost configuration was carried over from earlier research and not re-tuned for this
  benchmark.

## License

MIT, see [LICENSE.txt](LICENSE.txt).
