# Experiments

Each script is one research iteration. It writes to `experiments/results/<name>/<timestamp>/`, and only the
Markdown and text summaries in those folders are committed. CSV, parquet and PNG outputs stay local. Plans and full write-ups for each direction are in
`autoresearch/directions/`, and `autoresearch/RESEARCH_LOG.md` has one entry per run. `docs/findings.md`
summarises the conclusions.

Scripts read the market snapshot from `data/market/` and run from the repository root:

```bash
.venv/bin/python experiments/spike_iter01_spike_classifier.py
```

Numbers below come from the original evaluation (10 folds, 38-hour window, greedy dispatch, perfect-forecast
PnL 3,210.39 EUR). On 2026-12-05 three bugs were found in the dispatch and PnL code. The bugs can shift
rankings as well as absolute values, so these figures are a record of what was run, not evidence for a
conclusion. The canonical benchmark is now `make benchmark`; see `AGENTS.md`.

## Forecast error analysis

Which features improve direct XGBoost price forecasts.
Best result: residual load at lag 168 h, 90.76% capture. Raw generation covariates improved WAPE and reduced PnL.

| Script | Results |
|---|---|
| `run_forecast_error_analysis_iter2.py` | `results/forecast_error_analysis_iter2/` |
| `run_forecast_error_analysis_iter3.py` | `results/forecast_error_analysis_iter3/` |
| `run_forecast_error_analysis_iter4.py` | `results/forecast_error_analysis_iter4/` |

## Uncertainty modelling

Quantile XGBoost, scenario generation, and MIP versus greedy dispatch.
With the same forecast, MILP dispatch roughly doubled greedy PnL on a 3-fold subset. Trading on quantiles instead of the point forecast lost PnL.

| Script | Results |
|---|---|
| `run_uncertainty_modelling_iter1.py` | `results/uncertainty_modelling_iter1/` |
| `run_uncertainty_modelling_iter3.py` | `results/uncertainty_modelling_iter3/`, `results/uncertainty_quantile_trading.md` |
| `run_uncertainty_modelling_iter4.py` | `results/uncertainty_modelling_iter4/`, `results/uncertainty_stochastic_mip.md` |
| `copula_scenario_comparison.ipynb` | Independent versus empirical-copula scenarios |

## Stochastic programming

A two-stage MIP with the first hour fixed across scenarios. It lost 9.3% against deterministic MIP on 3 folds.

| Script | Results |
|---|---|
| `run_stochastic_program_iter1.py` | `results/stochastic_program_iter1/` |
| `run_stochastic_two_stage_fast.py` | `results/stochastic_two_stage_mip.md` |
| `merit_order_stochastic_mip_feasibility.py` | `results/stochastic_mip_feasibility/` |

## Merit-order model

A causal price model: forecast demand and renewables, then read the price off an empirical supply stack.
The end-to-end deterministic pipeline captured 21.39%, and even with perfect inputs the stack had 29.94% price WAPE.

| Script | What it does |
|---|---|
| `merit_order_iter01_historical_analysis.py` | Generation mix 2015 to 2025, nuclear exit, capacity data quality |
| `merit_order_iter02_censoring_diagnostic.py` | Which plant types are price-censored |
| `merit_order_iter03_generation_profiles.py` | Seasonal and intraday generation profiles |
| `merit_order_iter04_solar_forecast.py` | Ridge solar forecast |
| `merit_order_iter05_renewable_forecasts.py` | Wind, hydro and small renewables; found unreliable capacity columns |
| `merit_order_iter06_demand_forecast.py` | Ridge demand forecast |
| `merit_order_iter07_rf_upgrade.py` | RandomForest versus Ridge per component |
| `merit_order_iter08_supply_stack_curve.py` | Empirical supply stack and price synthesis |
| `merit_order_iter09_causal_pipeline.py` | End-to-end deterministic pipeline |
| `merit_order_iter10_stochastic_renewable_poc.py` | Renewable scenarios by residual bootstrap |
| `merit_order_iter11_joint_price_scenarios.py` | Joint demand, renewable and price scenarios |
| `merit_order_iter12_stochastic_dispatch_final.py` | Dispatch on the scenarios |
| `merit_order_residual_price_curve_poc.py` | Smooth residual-demand price curve in place of the step stack |
| `merit_order_import_export_layer_poc.py` | Net imports as a supply layer |

Results for each script are in `results/<script name without .py>/`. Two folders use shorter names:
`results/merit_order_iter03_profiles/` and `results/residual_price_curve_poc/`. The import/export results
are in `results/import_export_layer_poc/`.

## Weather (NWP) features

Open-Meteo ERA5 weather as inputs to the renewable forecasts.
Wind WAPE improved by 23.6 points onshore and 41.5 points offshore. A 3-fold pipeline check reached 63.06% capture, but it used actual demand, so the number is an upper bound.

| Script | Results |
|---|---|
| `nwp_iter01_cap_audit_and_fetch.py` | `results/nwp_iter01_cap_audit_and_fetch/`, data in `data/nwp/` |
| `nwp_iter02_solar_nwp_ridge.py` | `results/nwp_iter02_solar_nwp_ridge/` |
| `nwp_iter03_wind_nwp_forecast.py` | `results/nwp_iter03_wind_nwp_forecast/` |

## Price spikes and CVaR dispatch

A spike classifier, spike-aware scenarios, and CVaR dispatch.
The classifier reached AUROC 0.96. The CVaR dispatch results in this folder are invalid: the optimizer had a sign error that made it return a do-nothing schedule for every λ > 0 (fixed 2026-12-05, see `autoresearch/RESEARCH_LOG.md`). CVaR dispatch has not been tested with the corrected optimizer.

| Script | Results |
|---|---|
| `spike_iter01_spike_classifier.py` | `results/spike_iter01_spike_classifier/` |
| `spike_iter02_scenario_generator.py` | `results/spike_iter02_scenario_generator/` |
| `spike_iter03_cvar_dispatch.py` | `results/spike_iter03_cvar_dispatch/` |
| `spike_followup_p95_threshold.py` | `results/spike_followup_p95_threshold/` |

## Other

`reports/` contains the first SeasonalNaive and XGBoost baseline reports. `results/forecast_error_analysis_iter1/`
and `results/mad_ablation/` came from runs of `examples/run_walk_forward_backtest.py`.
