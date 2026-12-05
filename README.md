# Battery arbitrage on the German day-ahead market

A battery trading in the DE-LU day-ahead auction has to commit to an hourly schedule before it
knows the prices. This repository covers that decision end to end. It forecasts prices (point,
quantile and scenario forecasts), plans the schedule with a mixed-integer program, offers
stochastic and risk-averse versions of that program, and backtests each forecast by how much money
the battery makes when it trades on it.

The main finding is that over a year of daily refits, no model tested here earns more than a naive
forecast that copies prices from a similar earlier day. XGBoost has 25% lower RMSE than that naive
forecast, but the two earn the same within statistical noise.

## The decision problem

Each day the battery picks how much to charge ($u_h$) and discharge ($v_h$) in every hour $h$ of
the next day, based on a price forecast $\hat p$. The state of charge is $e_h$, charging and
discharging each keep a share $\eta^+ = \eta^- = \sqrt{0.9}$ of the energy, and a binary $\delta_h$ stops the battery from
charging and discharging in the same hour:

$$
\begin{aligned}
\max_{u,v,e,\delta}\quad & \sum_{h=0}^{H-1} \hat p_h\,(v_h - u_h) \\
\text{s.t.}\quad & e_{h+1} = e_h + \eta^+ u_h - v_h/\eta^-, \qquad h = 0,\dots,H-1 \\
& E_{\min} \le e_h \le E_{\max}, \qquad e_0 = E_0, \qquad e_H \ge E_0 \\
& 0 \le u_h \le \bar P\,\delta_h, \qquad 0 \le v_h \le \bar P\,(1-\delta_h), \qquad \delta_h \in \{0,1\}
\end{aligned}
$$

The schedule is then settled at the prices that actually cleared, $p^{\ast}$, which gives the
realised PnL $\Pi = \sum_h p^{\ast}_h (v_h - u_h)$. Solving the same program on $p^{\ast}$ gives the
oracle PnL $\Pi^{\ast}$. A model's capture is its total PnL over the oracle's,
$\sum_d \Pi_d / \sum_d \Pi^{\ast}_d$, summed over days $d$. HiGHS solves the program through
PyOptInterface. The stochastic and CVaR versions are written out in
[docs/methodology.md](docs/methodology.md).

## Main result

The benchmark runs 365 days, October 2024 to September 2025, for a 2 MWh / 1 MW battery with 90%
round-trip efficiency. Every model is retrained each day on the 365 days before the forecast. With
perfect foresight the battery would have earned 96,962 EUR over the year.

![Paired daily PnL difference against the similar-day naive forecast](docs/figures/benchmark/paired_differences.png)

Profit and forecast accuracy. Capture is total PnL over the oracle's; the second column is the mean
daily difference to the similar-day naive forecast, paired by day. Greedy capture is what a simple
rule earns on the same forecast (charge in the cheapest third of hours, discharge in the dearest
third).

| Model | Capture (95% CI) | vs naive, EUR/day (95% CI) | Greedy capture | RMSE (EUR/MWh) | WAPE | Spearman |
|---|---|---|---|---|---|---|
| Similar-day naive | 88.9% (87.3 to 90.5) | baseline | 54.0% | 38.0 | 59.6% | 0.79 |
| XGBoost, direct multi-step | 87.7% (85.3 to 89.7) | -3.4 (-9.7 to +2.1) | 50.4% | 28.3 | 42.5% | 0.82 |
| Last week's prices | 87.4% (85.5 to 89.2) | -4.1 (-8.1 to -0.4) | 54.4% | 45.1 | 76.3% | 0.78 |
| XGBoost + residual load | 87.1% (84.7 to 89.2) | -4.9 (-11.4 to +0.6) | 50.8% | 28.5 | 40.7% | 0.82 |
| Yesterday's prices | 86.3% (84.1 to 88.4) | -7.0 (-12.5 to -2.4) | 51.6% | 37.4 | 58.6% | 0.76 |
| MSTL | 85.3% (83.1 to 87.4) | -9.6 (-15.0 to -4.5) | 52.2% | 34.6 | 56.8% | 0.77 |
| XGBoost, quantile 0.8 + tail weights | 83.9% (81.5 to 86.2) | -13.3 (-19.8 to -7.2) | 57.5% | 35.8 | 61.5% | 0.80 |

Daily PnL and risk, in EUR per day. "Worst 5%" is the mean PnL of the 19 worst days. "Ahead of
naive" is the share of days with strictly higher PnL than the naive forecast; the two naive
variants often make the same forecast, so they tie on many days. "Drawdown vs naive" is the largest
amount a model fell behind the naive forecast from its best point in the year.

| Model | Mean | p5 | p50 | p95 | Worst day | Loss days | Worst 5% | Ahead of naive | Drawdown vs naive |
|---|---|---|---|---|---|---|---|---|---|
| Perfect foresight | 265.7 | 65.1 | 235.5 | 509.4 | 17.8 | 0 | 47.5 | | |
| Similar-day naive | 236.2 | 20.2 | 212.3 | 496.8 | -48.6 | 9 | -1.8 | | |
| XGBoost, direct multi-step | 232.9 | 31.4 | 210.7 | 463.9 | -91.3 | 7 | 2.7 | 48% | 1,960 |
| Last week's prices | 232.1 | 22.5 | 211.6 | 481.0 | -48.6 | 7 | -2.6 | 24% | 1,545 |
| XGBoost + residual load | 231.3 | 29.5 | 210.7 | 465.3 | -84.8 | 7 | 0.2 | 46% | 2,453 |
| Yesterday's prices | 229.2 | 21.3 | 207.1 | 480.7 | -81.6 | 8 | -0.3 | 16% | 2,949 |
| MSTL | 226.7 | -1.5 | 203.7 | 480.6 | -177.9 | 20 | -42.3 | 41% | 4,052 |
| XGBoost, quantile 0.8 + tail weights | 223.0 | 14.9 | 205.1 | 457.2 | -73.0 | 13 | -14.7 | 35% | 5,046 |

![Daily PnL distribution](docs/figures/benchmark/daily_pnl_distribution.png)

The similar-day naive forecast takes last week's prices on Mondays, Saturdays and Sundays and
yesterday's prices on the other days. It is the standard benchmark in the electricity price
forecasting literature. [docs/benchmark.md](docs/benchmark.md) has the protocol, the 25th and
75th percentiles, and more figures.

## Findings

### Lower forecast error did not mean more profit

XGBoost beats the naive forecast on RMSE, WAPE and rank correlation and still earns 3.4 EUR/day
less. A two-hour battery only acts on a few hours of each day: the two or three cheapest and the two
or three dearest, and only if the spread between them covers the 10% round-trip loss. A model
trained on squared error is rewarded for getting every hour's level right, and it tends to pull
extreme prices towards the mean. Those extremes are exactly what the optimiser trades on. This is
the standard case for decision-focused learning, where the forecast is trained on the optimiser's
regret, and these results are consistent with it.

The daily distribution shows where the mean difference comes from. Median daily PnL is almost the
same for every model (204 to 212 EUR). On the four fifths of days with the least arbitrage value,
XGBoost earns 3.6 EUR/day more than the naive forecast (95% interval 0.4 to 6.8). On the most
valuable fifth it earns 31.1 EUR/day less (-60.8 to -6.8). Its five worst days against the naive
forecast cost 1,855 EUR, more than its whole shortfall for the year (1,229 EUR). The worst was 12
December 2024: the price peaked at 936 EUR/MWh, and XGBoost's highest forecast was 306. XGBoost is
the better model on ordinary days and loses on the days with the largest price swings.

![XGBoost minus similar-day naive by day value](docs/figures/benchmark/difference_by_day_value.png)

The optimiser matters more than the choice between these forecasts. On the same naive forecast, a
greedy rule that charges in the cheapest third of hours and discharges in the dearest third captures
54.0%, while the MILP captures 88.9%.

### Where the remaining money is

The naive forecast misses 10,737 EUR of the oracle's 96,962 EUR. The shortfall is spread across the
year: the worst 10 days account for 17% of it, and the worst 37 days (a tenth of the year) for 41%.
If we knew each morning whether the naive forecast or XGBoost would do better that day and used
that one, capture would rise from 88.9% to 92.9%. That is the most that choosing between the two
each day can gain.

Most of the shortfall comes in winter. From March to October XGBoost and the naive forecast capture
about the same (93.0% and 92.2%). From November to February XGBoost drops to 71.8% and the naive
forecast to 79.2%.

![Capture by month](docs/figures/benchmark/monthly_capture.png)

### Stochastic programming adds nothing to this setup

The repository can solve scenario-based stochastic programs, but in the day-ahead setup above they
give the same schedule as a deterministic solve on the mean forecast. The schedule $x = (u, v)$ is
fixed before prices are known, the constraints $X$ do not involve prices, and PnL is linear in $p$.
So

$$
\arg\max_{x \in X} \mathbb{E}\big[p^\top A x\big] = \arg\max_{x \in X} \mathbb{E}[p]^\top A x ,
$$

and the value of the stochastic solution is zero. A unit test confirms this numerically. Scenarios
start to change the decision once the model includes a risk measure (CVaR, implemented in the
Rockafellar-Uryasev linear form), a later market to correct the position in (intraday trading), or
bids whose volume depends on the clearing price (bid curves).

The scenarios come from two generators. One adds bootstrapped blocks of past forecast errors to the
point forecast. The other samples from quantile forecasts by inverting each hour's distribution,
using rank vectors from past days so that errors stay correlated across hours as they were
historically (an empirical copula).

## How the evaluation works

The protocol lives in `src/energy_trading/evaluation/day_ahead_backtest.py`.

Each forecast is made at local midnight before the traded day. Bids close at noon the day before,
when all earlier day-ahead prices are public but demand and generation figures only run up to that
morning. Features built from demand and generation therefore use lags of at least 37 hours. A
24-hour lag on residual load looks harmless, but it would leak the previous afternoon's actuals.

Days are Europe/Berlin calendar days, so the backtest has 23-hour and 25-hour days at the clock
changes. The data itself is stored in UTC.

The oracle's PnL varies much more from day to day than the models differ from each other. Capture
intervals therefore overlap even when one model is clearly worse, so models are compared with a
paired bootstrap on daily PnL differences. Last week's prices and the similar-day forecast are an
example: their capture intervals overlap (85.5 to 89.2% and 87.3 to 90.5%), but the paired
difference is -4.1 EUR/day with an interval of -8.1 to -0.4.

Every optimiser and PnL function is tested on cases with a known answer, mainly in
`tests/test_dispatch_physics.py`. Flat prices must earn nothing from an empty battery, and a perfect
forecast must beat every heuristic. The stochastic program must match mean-price dispatch, CVaR with
zero weight must match the risk-neutral model, and raising the CVaR weight must lower expected PnL
and raise the worst case.

## Fundamental price modelling (experimental)

`src/energy_trading/merit_order/` models the price from the supply side: forecast demand and
renewable output, then map the residual demand to a price through the merit order. It contains:

- A censoring diagnostic for generation data. For power plants that are dispatched on demand, the
  data shows how much they ran, which depends on price, and says little about how much they could
  have run. Reported capacity turned out to be unreliable for every technology except solar, so the
  generation models predict MW directly.
- Price curves that map residual demand to price for each calendar quarter, an explicit supply
  stack, and cross-border net positions from ENTSO-E.
- Weather features from Open-Meteo forecasts. They cut the WAPE of the onshore wind forecast by
  23.6 points and the offshore one by 41.5 points.
- A classifier for price spikes, defined as prices above the rolling 90-day 90th percentile.
  XGBoost reaches an AUROC of 0.964 and average precision of 0.736, and isotonic calibration lowers
  the Brier score from 0.127 to 0.051. A scenario generator turns its probabilities into spike paths
  that persist across neighbouring hours.

As a price forecast, the supply-side model is still well behind the direct models. Its parts are
useful for explaining prices and for generating scenarios with realistic spikes.

## How the research was run

Coding agents (Claude Code and Codex) ran most experiments in `experiments/`, following a loop
defined in [`autoresearch/`](autoresearch/). Each iteration takes a direction from a ranked
backlog, writes one script, runs it, and logs the result against a fixed baseline in
`RESEARCH_LOG.md`. [`AGENTS.md`](AGENTS.md) has the rules and the pitfalls found along the way, and
[docs/findings.md](docs/findings.md) summarises each direction.

## Next steps

Better day-ahead forecasts can win back at most the 11% of oracle PnL that the naive forecast
misses, and picking the better of naive and XGBoost each day would recover at most 4 points of it.
The bigger gains are in decisions the current setup does not model.

1. Move to 15-minute prices (the day-ahead auction has cleared in quarter hours since 1 October
   2025) and add the intraday auctions. The battery would take a day-ahead position and then adjust
   it intraday as forecasts improve. That makes it a two-stage stochastic program, and the scenarios
   start to matter because the intraday stage can correct the first decision.
2. Train the forecast on dispatch regret, or learn which of the naive forecast and XGBoost to use
   each day.
3. Replace the fixed day-ahead schedule with bid curves built from scenarios, and run CVaR dispatch
   on the benchmark with scenarios from the spike model.
4. Repeat the benchmark for a four-hour battery. It trades on more hours of each day, so the
   ranking of prices matters more and the models may separate.

## Running it

Python 3.11. Market data is not in the repository. Downloading it needs a free API key for the
ENTSO-E Transparency Platform.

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
| `src/energy_trading/forecast/` | Forecaster interface; naive, MSTL, SARIMAX, Ridge, random forest and direct multi-step XGBoost (point and quantile); scenario generators |
| `src/energy_trading/optimization/` | Deterministic MILP, stochastic program, CVaR |
| `src/energy_trading/evaluation/` | Day-ahead backtest, PnL functions, bootstrap statistics, forecast metrics |
| `src/energy_trading/merit_order/` | Supply stack, residual-demand price curves, cross-border flows, weather features, spike model |
| `src/energy_trading/data/` | ENTSO-E download, cache and loaders |
| `tests/` | About 300 unit tests |
| `examples/` | Benchmark runner, figures, demos |
| `experiments/` | One script per research iteration, with short result summaries |
| `docs/` | Benchmark write-up, methodology, architecture, research notes |
| `autoresearch/` | Prompts, research directions and log for the agent loop |

## Limitations

- One market, one year and one battery size.
- Hourly prices only.
- The battery is a price taker with perfect execution. Bid curves, fees, degradation, imbalance
  costs and intraday trading are not modelled.
- The XGBoost settings come from earlier research and were not re-tuned for this benchmark.

## License

MIT, see [LICENSE.txt](LICENSE.txt).
