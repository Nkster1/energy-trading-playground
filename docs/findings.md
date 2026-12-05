# Research directions and what still stands

Between May and December 2026 the research loop in `autoresearch/` ran eight directions. All PnL
and capture figures from that period came from the old evaluation: 10 folds of 38 hours, with an
optimizer that could sell energy it never stored and a greedy simulator that could sell before it
bought (see the 2026-12-05 entry in `autoresearch/RESEARCH_LOG.md`). Those PnL figures are
not comparable with [benchmark.md](benchmark.md) and are not repeated here. Forecast-accuracy,
classifier and calibration metrics do not depend on the dispatch code, so they still hold.

The table gives each direction's status after the fix. The plan and per-iteration results for each
are in `autoresearch/directions/`, and the scripts are in `experiments/` (indexed in
[experiments/README.md](../experiments/README.md)).

| Direction | What was built | Still holds | Needs rerun on the new benchmark |
|---|---|---|---|
| Forecast error analysis | XGBoost lag and feature ablations, residual-load lags | Direct multi-step models need the dense lag set 1 to 24; with sparse lags the forecast inverted the daily price ranking (Spearman -0.47) | Done: the residual-load feature (lag 168) adds nothing measurable (-4.9 EUR/day against the naive forecast, interval includes zero) |
| Uncertainty modelling | Quantile XGBoost, quantile-filtered greedy trading | Nothing: all of its results were PnL figures | Done for the q0.8 plus tail-weight variant, which is the worst model in the benchmark (83.9%) |
| Stochastic program | Non-anticipative scenario MILP, two-stage variant | Full-horizon non-anticipative dispatch with a linear objective equals mean-price dispatch (proved, and checked in the tests) | Two-stage recourse |
| CVaR optimization | CVaR battery optimizer | The earlier result was produced by a sign error; the corrected optimizer passes the trade-off tests | The whole ablation |
| Merit-order modelling (12 iterations) | Generation profiles, solar, wind and demand forecasts, an empirical supply stack, end-to-end causal price forecast | Reported plant capacity is unreliable except for solar, so targets must be absolute MW; random forests forecast solar and demand well; the step supply stack had 29.9% WAPE even with perfect inputs | End-to-end dispatch value, though it was far below the direct price models in the old evaluation |
| Import/export layer | ENTSO-E net position fetch and checks | The price residual correlates at -0.22 with an import-only proxy, so the signed net position is needed | Price model with import conditioning |
| NWP causal pipeline (3 of 6 iterations) | Open-Meteo weather features for solar and wind | Weather features cut onshore wind WAPE by 23.6 points and offshore by 41.5 points; solar reached 37.5% WAPE | Everything with dispatch; the old three-fold check also used actual future demand |
| Spike prediction | Spike classifier, spike scenario generator | XGBoost classifier AUROC 0.964 and average precision 0.736; isotonic calibration cut the Brier score from 0.127 to 0.051 | CVaR dispatch on spike scenarios |
| Forecast feature engineering v2 | Proposal only | | Economically weighted ranking loss, spread targets |

## What the next iteration should test

The benchmark shows that winter (November to February) is where all price-only models lose value,
and where XGBoost falls furthest behind the naive forecast (71.8% against 79.2% capture). Wind
drives most winter price variation, which makes the weather-feature work the most promising
direction to finish: a wind forecast built from weather data, fed into the price model, and judged
by paired daily PnL against the similar-day naive forecast on the winter months.
