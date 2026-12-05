# Day-ahead benchmark

How much of the perfect-foresight arbitrage value does each price forecast capture when a battery
is actually dispatched on it? Run with `make benchmark` (about 25 minutes on 9 cores); figures with
`.venv/bin/python examples/plot_benchmark.py <run dir>`. The table below is in
`docs/benchmark_summary.csv`.

## Setup

- Market: DE-LU day-ahead, hourly prices from ENTSO-E.
- Period: 365 delivery days, 1 October 2024 to 30 September 2025, one fold per day.
- Delivery day: a Europe/Berlin calendar day (23 or 25 hours on the two DST days).
- Information set: the forecast origin is midnight before the delivery day. Bids close at 12:00 the
  day before, by which time every earlier day-ahead price is public. Demand and generation actuals
  for that afternoon are not, so covariates may only use lags of 37 hours or more. The residual-load
  model uses a 168-hour lag for this reason.
- Training: each model is refit every day on the 365 days before the origin.
- Battery: 2 MWh, 1 MW, 90% round trip (split evenly between charge and discharge), starting each
  day empty and required to end it at least empty.
- Dispatch: a MILP (HiGHS) plans the day on the forecast; the plan is then paid at actual prices.
  The oracle runs the same MILP on actual prices and earned 96,962 EUR over the year.
- Metric: capture = total realised PnL / total oracle PnL. Intervals are 95% bootstrap intervals
  over days. Model comparisons use the mean daily PnL difference, paired by day, because the
  day-to-day variation in arbitrage value is much larger than the differences between models.

## Results

| Model | Capture | 95% CI | PnL (EUR) | vs similar-day naive (EUR/day) | Spearman | WAPE | RMSE |
|---|---|---|---|---|---|---|---|
| Similar-day naive | 88.9% | 87.3 to 90.5% | 86,226 | baseline | 0.79 | 59.6% | 38.0 |
| XGBoost | 87.7% | 85.3 to 89.7% | 84,997 | -3.4 [-9.7, +2.1] | 0.82 | 42.5% | 28.3 |
| Last week's prices | 87.4% | 85.5 to 89.2% | 84,725 | -4.1 [-8.1, -0.4] | 0.78 | 76.3% | 45.1 |
| XGBoost + residual load (lag 168 h) | 87.1% | 84.7 to 89.2% | 84,421 | -4.9 [-11.4, +0.6] | 0.82 | 40.7% | 28.5 |
| Yesterday's prices | 86.3% | 84.1 to 88.4% | 83,658 | -7.0 [-12.5, -2.4] | 0.76 | 58.6% | 37.4 |
| MSTL (24 h + 168 h seasons) | 85.3% | 83.1 to 87.4% | 82,734 | -9.6 [-15.0, -4.5] | 0.77 | 56.8% | 34.6 |
| XGBoost, q0.8 loss + tail weights | 83.9% | 81.5 to 86.2% | 81,381 | -13.3 [-19.8, -7.2] | 0.80 | 61.5% | 35.8 |

The similar-day naive forecast takes last week's prices on Monday, Saturday and Sunday and
yesterday's prices on the other days. It is the standard naive benchmark in the electricity price
forecasting literature and needs no fitting.

![Paired daily PnL difference against the similar-day naive forecast](figures/benchmark/paired_differences.png)

## What the results say

No model beats the similar-day naive forecast. XGBoost comes closest, 3.4 EUR/day behind with an
interval that includes zero, so the two are indistinguishable on this year of data.

Forecast error does not predict trading value. XGBoost cuts RMSE by a quarter (28.3 against 38.0
EUR/MWh) and has the best rank correlation with actual prices, yet earns slightly less. With a
two-hour battery the MILP only needs to find the cheapest and the most expensive two or three hours
of the day, and the naive forecast usually gets those right.

The losses are concentrated in winter. From March to October XGBoost captures 93.0% against 92.2%
for the naive forecast. From November to February it captures 71.8% against 79.2%, and in December
62.5% against 74.3%. Winter carries a quarter of the year's arbitrage value, so this is where a
better model would pay off.

![Capture by month](figures/benchmark/monthly_capture.png)

Two earlier ideas did not hold up. Residual load at a 168-hour lag (the best feature in the old
evaluation) adds nothing measurable, and the quantile-plus-tail-weighting loss, which was meant to
stop XGBoost from compressing price amplitude, is the worst model in the table.

The dispatch method matters more than the choice between these forecasts. With the same similar-day
forecast, the greedy heuristic (charge in the cheapest third of hours, discharge in the most
expensive third, in time order) captures 54.0%, against 88.9% for the MILP.

![Cumulative shortfall against perfect foresight](figures/benchmark/cumulative_shortfall.png)

## Limitations

- One market, one year and one battery size. A longer battery needs the ranking of more hours to
  be right and could separate the models more.
- Prices are hourly. From 1 October 2025 the day-ahead market clears in 15-minute periods, which
  this data does not cover.
- The battery is a price taker with perfect execution: no bid curves, fees, degradation cost,
  imbalance or intraday trading.
- The XGBoost configuration is the one from the earlier research; it was not re-tuned for this
  protocol.

## Changes from the earlier evaluation

The earlier evaluation scored 10 folds of 38 hours starting at 10:00 UTC the day before delivery,
and its PnL code had three bugs: the optimizer could sell energy in the last hour that it never
stored, the greedy simulator could sell before it bought, and the CVaR optimizer returned a
do-nothing schedule. Details are in the 2026-12-05 entry of `autoresearch/RESEARCH_LOG.md`.
Figures from before that date, including the 85.76% and 90.76% capture numbers, are not
comparable to this table.
