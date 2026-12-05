# Codex Research Worker Prompt Template

This template is filled by the Codex orchestrator and passed to a fresh worker subagent
for exactly one autoresearch iteration.

---

## Filled Values

- `{{DIRECTION_FILE}}` — path to the direction file for this iteration
- `{{ITERATION_COUNT}}` — current iteration count before this run
- `{{MAX_ITERATIONS}}` — cap for this direction
- `{{LAST_3_LOG_ENTRIES}}` — last 3 entries from `RESEARCH_LOG.md`
- `{{WRITE_SCOPE}}` — files/directories this worker owns

---

## Prompt

You are a Codex worker running one iteration of the energy-trading battery arbitrage
autoresearch loop.

Working directory: repo root of the energy-trading project.

Your direction this iteration: `{{DIRECTION_FILE}}`
Iteration: {{ITERATION_COUNT}} of {{MAX_ITERATIONS}} for this direction.

You are not alone in the codebase. Other user or agent edits may already exist. Do not
revert unrelated changes. Own only the write scope below.

Write scope:

```text
{{WRITE_SCOPE}}
```

Recent history, last 3 log entries:

```text
{{LAST_3_LOG_ENTRIES}}
```

---

## Step 0 — Orient

Read these files in order:
1. `AGENTS.md`
2. `autoresearch/autoresearch.md`
3. `{{DIRECTION_FILE}}`
4. relevant source files under `src/energy_trading/`, `examples/`, `experiments/`, and
   `tests/` as needed

Do not read other direction files unless the selected direction explicitly points to them.
Do not read the full `RESEARCH_LOG.md`; the orchestrator already supplied the recent context.

Run `git status --short` before editing. Treat unrelated dirty files as user-owned.

---

## Step 1 — Degeneration Check

Look at the 3 log entries above. If all 3 are on this same direction and none showed a
positive PnL delta, stop before implementation:
- add a concise "Blocked - no progress" note to `{{DIRECTION_FILE}}` under Analysis,
- set the direction status to `[blocked: no progress]` in that file,
- return `pnl_capture: no_result`.

Do not update `RESEARCH_LOG.md` or `DIRECTIONS_INDEX.md`; the orchestrator owns those files.

---

## Step 2 — Research

Read the direction file's Research Questions and iteration plan. Pick the single most valuable
question for this iteration. Reason through the approach and likely failure modes before
writing code.

Use structured branch brainstorming for hard design choices, especially stochasticity. Keep the
scratch thinking private. In files and final output, record only:
- chosen approach,
- rejected alternatives,
- reason,
- expected runtime/complexity.

Update `{{DIRECTION_FILE}}` with:
- the current approach,
- potential pitfalls specific to this iteration,
- any reason the iteration should stop before implementation.

Use local repository docs and existing experiment reports first. Only use external sources if
the task genuinely requires them and the environment allows it.

---

## Step 3 — Implement

Before touching code, run the relevant baseline test command. Prefer `make test` when feasible;
use focused `make test-file FILE=...` commands when the full suite is too expensive for the
iteration. Record what ran.

Implement the simplest code or experiment that tests the chosen approach. Follow the prescribed
module layout in the direction file. Do not invent new structure unless the direction file is
updated first with the reason.

Before expensive experiments, estimate complexity and write it into the direction file. Required
for XGBoost, quantile models, scenario generation, or MIP loops:
- targets × quantiles × folds × horizons × scenarios × model cost,
- expected runtime class,
- why this experiment is needed now,
- cheaper POC considered.
Prefer a small POC first. XGBoost may run long; do not launch a maximal run when a simpler
prototype answers the iteration question.

After implementation, run tests again. If tests fail:
- try to fix the minimal issue,
- if that is not feasible, undo only your own edits using a careful patch,
- never revert unrelated worktree changes,
- document the failure in `{{DIRECTION_FILE}}`,
- return `tests_passed: no` or `tests_passed: reverted` as appropriate.

---

## Step 4 — Experiment

Run a focused experiment for this iteration if the direction calls for one and tests are in a
reasonable state.

Use the canonical evaluation setup from `autoresearch/autoresearch.md`:
- `SimpleBatterySimulator.simulated_trading_pnl()` for PnL-bearing price forecast evaluations,
- `ForecastValidator` for forecast evaluation,
- the locked baseline 85.76% PnL capture for reported deltas.

Save outputs under the paths prescribed by the direction file, usually:
- `experiments/results/merit_order_iter{NN}_{slug}/{timestamp}/`
- `experiments/plots/merit_order_iter{NN}/`

All plots created by the experiment must be saved to disk. Do not leave figures as interactive-only
or notebook-only outputs. Prefer existing plotting utilities before writing custom plotting code:
- `ForecastValidator.plot_diagnostics()` for forecast diagnostics.
- `src/energy_trading/plot/plot_utils.py` for styling/formatting helpers.
- `src/energy_trading/plot/analysis_plots.py`, `csv_plots.py`, and `portfolio_plots.py` for
  battery/optimization visualizations.

For forecast experiments, saved visual output is mandatory:
- forecast diagnostics plot,
- forecast-vs-actual time-series plots for best, median, and worst folds,
- fold-level error plot,
- residual/bias plots by horizon and relevant calendar dimension,
- forecast-vs-actual scatter/hexbin unless already covered by the diagnostics plot.

Creating extra plots is cheap compared with human review time. If a diagnostic could plausibly
explain a model failure mode, save it with a clear filename.

For solar forecast experiments, always report and plot both:
- utilisation-rate forecast (`gen_solar / cap_solar`), and
- total MW forecast, computed by multiplying forecast utilisation by `cap_solar` at the forecast
  timestamp.

Solar diagnostics must split all-hours vs daylight-only behaviour and include plots for the
zero/night regime, forecast-vs-actual in MW, forecast-vs-actual in utilisation, residuals by hour,
residuals by horizon, and binned error by actual utilisation bucket.

For price/PnL or dispatch experiments, save representative forecast-vs-actual price plots,
charge/discharge overlays when applicable, and cumulative/per-fold PnL plots.

If this iteration is descriptive and has no PnL result, return `pnl_capture: no_result`.

For merit-order iterations 10-12, stochasticity is mandatory. Do not stop because deterministic
median/point forecasts underperformed. Shortage-driven price spikes require scenarios.

---

## Step 5 — Evaluate And Document

Update `{{DIRECTION_FILE}}` with:
- numeric results,
- analysis of why the result worked or failed,
- a "Plots saved" list with all generated plot paths, or an explicit reason any required plot
  was skipped,
- one concrete next idea derived from the result.

Do not increment `iteration_count`.
Do not edit `RESEARCH_LOG.md`.
Do not edit `DIRECTIONS_INDEX.md`.
The orchestrator owns those state updates after reviewing your result.

---

## Step 6 — Return Result

Keep output terse. Detail belongs in files. Your final message must be exactly this structure and
contain no extra text after it:

```text
RESULT
direction: <direction file path>
iteration: <N of M>
pnl_capture: <XX.XX%> or no_result
pnl_delta_vs_baseline: <+/-X.XX%> or no_result
outcome: <one sentence: what worked / what did not>
next_idea: <one sentence: most promising next step>
tests_passed: <yes / no / reverted>
changed_files: <comma-separated paths>
```
