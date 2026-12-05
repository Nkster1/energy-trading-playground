# Claude Code Single-Workspace Research Instructions

Use this file as the complete handoff for the next autonomous Claude Code run.

## Mode

Operate only in:

```text
<projects>/energy-trading
```

Ignore the sibling worktrees:

```text
<projects>/energy-trading-codex
<projects>/energy-trading-claude
```

The worktree split is deprecated for this run. Work directly in the main workspace, as before.

## Hard Rules

- Do not merge, rebase, reset, delete, or auto-commit.
- Do not revert unrelated edits.
- Do not edit sibling worktrees.
- Do not edit `autoresearch/RESEARCH_LOG.md`, `autoresearch/DIRECTIONS_INDEX.md`, or `autoresearch/directions/*.md` unless explicitly asked later.
- Keep terminal/chat output short. Save details to markdown/result files.
- Plots are cheap and valuable. Save every plot created by an experiment.
- Forecast and synthetic-price work must include visual inspection plots unless docs-only.
- Before expensive modelling, write a complexity judgment. If a model or optimizer may run long, prefer a smaller POC.
- Never print secrets. Load `ENTSOE_API_KEY` from env or `.env` only if needed.

## Context

The 12-iteration causal merit-order workflow is complete.

Current result:

- best causal stochastic POC: about `21.39%` PnL capture
- locked baseline: `85.76%`
- v1 best direct-price model: `90.76%`

Conclusion so far:

- causal decomposition is useful diagnostically
- current implementation is not competitive
- median forecasts cannot create scarcity spikes
- next work should focus on imports/exports, residual-demand price curves, stochastic tails, weather/NWP, outages, and reserve-margin stress

Useful files to inspect first:

- `autoresearch/directions/merit_order_modeling.md`
- `autoresearch/RESEARCH_LOG.md`
- `experiments/merit_order_iter09_causal_pipeline.py`
- `experiments/merit_order_iter10_stochastic_renewable_poc.py`
- `experiments/merit_order_iter11_joint_price_scenarios.py`
- `experiments/merit_order_iter12_stochastic_dispatch_final.py`
- `experiments/results/`

## Result Convention

For each task, create:

```text
autoresearch/agent_runs/claude_single/<task_id>/result.md
```

Use this format:

```text
# Result: <task id>

## What changed
<short bullets>

## Result
<numbers, files, plots, or core conclusion>

## Complexity judgment
<why this was small enough, or why it was stopped>

## Evidence
<files/results inspected>

## Tests
<commands and pass/fail; docs-only tasks may say not applicable>

## Files touched
<paths>

## Risks
<open risks or weak assumptions>

## Next
<one to three concrete next steps>
```

## Task 001: ENTSO-E Import/Export Data Discovery + Residual Layer POC

Goal: find and pull the actual ENTSO-E import/export or cross-border exchange data needed for the causal merit-order model, then test whether it explains part of the merit-order miss.

Allowed write scope:

- `src/energy_trading/data/entsoe_api/entsoe_datasets.py`
- `src/energy_trading/data/entsoe_api/entsoe_raw_data_manager.py`
- `examples/fetch_entsoe_raw_data.py`
- `src/energy_trading/merit_order/import_export_layer.py`
- `tests/test_import_export_layer.py`
- `tests/test_entsoe_crossborder_dataset.py`
- `experiments/merit_order_import_export_layer_poc.py`
- `experiments/results/import_export_layer_poc/**`
- `docs/research_notes/entsoe_import_export_data.md`
- `autoresearch/agent_runs/claude_single/001_entsoe_import_export_data_poc/result.md`

Required steps:

1. Inspect:
   - `src/energy_trading/data/entsoe_api/api_schema.json`
   - `docs/design/raw_data_system_readme.md`
   - `docs/design/dataset_creation_instructions.md`
   - `examples/fetch_entsoe_raw_data.py`
   - `src/energy_trading/data/entsoe_api/entsoe_datasets.py`
   - `src/energy_trading/data/entsoe_api/entsoe_raw_data_manager.py`
2. Confirm installed `entsoe-py` methods:
   - `query_net_position(country_code, start, end, dayahead=True)`
   - `query_crossborder_flows(country_code_from, country_code_to, start, end)`
   - `query_scheduled_exchanges(country_code_from, country_code_to, start, end, dayahead=True)`
   - `query_physical_crossborder_allborders(country_code, start, end, export=...)`
   - `query_import(country_code, start, end)`
   - `query_generation_import(country_code, start, end)`
   - `query_net_transfer_capacity_dayahead(...)`
   - `query_unavailability_transmission(...)`
3. Verify ENTSO-E area codes from `entsoe.mappings.Area`. Likely candidates: `DE_LU`, `DE_AT_LU`, `FR`, `NL`, `BE`, `CH`, `AT`, `CZ`, `PL`, `DK_1`, `DK_2`.
4. If `ENTSOE_API_KEY` is available, pull a 7-14 day hourly post-2019 sample for `DE_LU`.
5. Save raw and standardized sample under `experiments/results/import_export_layer_poc/<timestamp>/`.
6. If API/network is unavailable, implement wrappers with mocked tests and write exact command to run later.
7. Standardize sign convention: positive means net import into DE_LU, negative means net export from DE_LU.
8. Compare actual ENTSO-E import/export data against inferred residual supply. If signs disagree, trust ENTSO-E and document mismatch.

Also check if these ENTSO-E resources help scarcity/spike modelling:

- day-ahead load forecast
- day-ahead wind/solar forecast
- generation forecast
- generation/production unit unavailability
- transmission unavailability
- net transfer capacity
- balancing energy/prices
- imbalance prices/volumes
- hydro reservoir/storage levels

Required plots:

- net position over sample window
- per-border scheduled or physical flows if available
- actual ENTSO-E import/export vs inferred residual layer
- residual layer time-series sample
- residual layer distribution by hour/month
- price actual vs synthetic before/after
- error by residual-demand bin

Done:

- `docs/research_notes/entsoe_import_export_data.md` states which API methods worked, failed, and should become production input.
- test exists for sign convention/clipping/no-time-travel behavior.
- experiment writes `summary.md`.

## Task 002: Residual-Demand-To-Price Curve POC

Goal: build a small alternative to the deterministic supply-stack price synthesizer by fitting a causal residual-demand-to-price curve.

Allowed write scope:

- `src/energy_trading/merit_order/residual_price_curve.py`
- `tests/test_residual_price_curve.py`
- `experiments/merit_order_residual_price_curve_poc.py`
- `experiments/results/residual_price_curve_poc/**`
- `docs/research_notes/residual_price_curve_poc.md`
- `autoresearch/agent_runs/claude_single/002_residual_demand_price_curve_poc/result.md`

Use simple methods first:

- binned median and high-quantile curves
- isotonic regression if cheap
- quarter/month conditioned curves
- optional scarcity-tail override for top residual-demand bins

Separate:

1. price synthesis bottleneck under perfect residual demand
2. demand/renewable forecast error bottleneck
3. time-regime conditioning effect on tail error

Required plots:

- residual demand vs price scatter with fitted median/high quantile
- calibration by residual-demand bin
- actual vs synthetic price for one representative month
- tail error for top 5% residual-demand hours
- quarter/month curve comparison

Done:

- tests for monotonicity/binning/prediction shape
- `summary.md` with WAPE/MAE/tail error and PnL proxy if cheap

## Task 003: Full-Horizon Stochastic Dispatch Feasibility

Goal: decide whether a full-horizon non-anticipative stochastic dispatch POC is feasible now. Implement only the smallest useful version.

Allowed write scope:

- `src/energy_trading/optimization/nonanticipative_stochastic_optimizer.py`
- `tests/test_nonanticipative_stochastic_optimizer.py`
- `experiments/merit_order_stochastic_mip_feasibility.py`
- `experiments/results/stochastic_mip_feasibility/**`
- `docs/research_notes/stochastic_mip_feasibility.md`
- `autoresearch/agent_runs/claude_single/003_full_horizon_stochastic_mip_feasibility/result.md`

First write a complexity estimate:

- variables by hours/scenarios/batteries
- constraints needed
- solver risk
- existing optimizer reuse

If too high, stop after memo plus tiny toy example.

Small POC shape:

- one battery
- 24-48 hours
- 3-5 scenarios
- shared first-stage action or non-anticipative prefix
- scenario-weighted expected value objective

Required plots:

- scenario price paths
- stochastic vs deterministic dispatch
- SOC trajectories
- realised PnL comparison on toy sample

## Task 004: Final Merit-Order Critique

Goal: write an independent critique of the completed 12-iteration workflow.

Allowed write scope:

- `docs/research_notes/merit_order_final_critique.md`
- `autoresearch/agent_runs/claude_single/004_final_merit_order_critique/result.md`

Questions:

- Which causal decomposition parts are still defensible?
- Which assumptions failed empirically?
- Which errors are missing features vs wrong modelling layer?
- Where did stochasticity help?
- What result would justify continuing after iteration 12?

## Task 005: Scarcity Spike Event Model Design

Goal: design the next stochastic layer: an event-conditioned scarcity spike model.

Allowed write scope:

- `docs/research_notes/scarcity_spike_event_model.md`
- `autoresearch/agent_runs/claude_single/005_spike_event_model_design/result.md`

Cover:

- candidate event labels
- causal features available now
- missing external features
- simple baseline model
- stochastic scenario generation
- required calibration plots
- dispatch integration

## Task 006: Weather/NWP Feature Plan

Goal: plan weather/NWP features for wind and solar without overbuilding.

Allowed write scope:

- `docs/research_notes/weather_nwp_feature_plan.md`
- `autoresearch/agent_runs/claude_single/006_weather_nwp_feature_plan/result.md`

Answer:

- key features for solar, wind onshore, wind offshore
- practical public/historical data sources
- smallest offline dataset worth adding
- no-time-travel enforcement
- mandatory plots
- interaction with utilisation-rate forecasters

## Task 007: Next Research Direction Proposal

Goal: draft the next 6-iteration research direction after the completed merit-order workflow.

Allowed write scope:

- `docs/research_notes/next_merit_order_research_direction.md`
- `autoresearch/agent_runs/claude_single/007_next_research_direction/result.md`

Include:

- thesis
- success metric
- locked baseline
- 6-iteration plan max
- required code modules
- required plots
- stop conditions
- first tasks for Claude Code

Do not edit actual direction/index/log state yet.
