# Auto Research — Process Specification

This file defines the research loop process. It is the source of truth for how the agent operates.
The research goals and direction backlog live in `DIRECTIONS_INDEX.md` and `directions/`.

---

## The Loop

Each iteration moves through these phases in order:

```
pick → research → implement → experiment → evaluate → document → reprioritize → pick → ...
```

Phases must be completed in order. Do not skip phases. Each phase has an output contract that
must be satisfied before advancing to the next.

---

## Phase Contracts

### 0. Degeneration check (before every Pick)
Before selecting a direction, read the last 3 entries in `RESEARCH_LOG.md`.
If all 3 are on the same direction **and** none showed a positive PnL delta, you must switch
to the next-highest priority direction regardless of the index ordering. Log the switch reason.
This is not optional — it is the primary defence against rabbit holes.

### 1. Pick
- Read `DIRECTIONS_INDEX.md` and select the highest-priority direction that is not blocked.
- Check the direction file's `iteration_count`. If it equals `max_iterations`, mark the direction
  `[blocked: cap reached]`, update `DIRECTIONS_INDEX.md`, and pick the next eligible direction.
- Output: record chosen direction file path and a one-line rationale in `RESEARCH_LOG.md`.

### 2. Research
- Read the chosen direction file. Review relevant existing code and experiment reports.
- If external literature is needed, use a cheap model (haiku) to scan and summarize.
- Reason deeply about the approach before committing to it — use opus for this reasoning step.
- Identify failure modes in advance. If the approach looks flawed, update the direction file and reprioritize before implementing anything.
- Output: updated direction file with a "Current approach" section and a "Potential pitfalls" section.

### 3. Implement
- Write the simplest code that could work. No premature abstractions.
- Run `pytest` before starting — record the baseline pass count.
- All existing tests must still pass after implementation.
- Output: working code committed (or staged), `pytest` passing.

### 4. Experiment
- Run a focused experiment that tests the implemented idea.
- Use the canonical evaluation setup: `energy_trading.evaluation.day_ahead_backtest` (one fold per
  delivery day, MILP dispatch, PnL at actual prices), run through `examples/run_benchmark.py`.
  Short experiments may use fewer delivery days, but must say how many and report the bootstrap interval.
- Save raw results under `experiments/results/` and plots under `experiments/plots/`
  and/or the iteration's timestamped results directory.
- Every plot created during the experiment must be saved to disk. Do not rely on
  interactive display or unsaved matplotlib figures.
- Output: experiment results saved to disk.

### 5. Evaluate
- Compare results against the current baseline (record in direction file).
- Compute PnL capture ratio delta vs. baseline.
- Analyze *why* the result was good or bad — do not just report numbers.
- Output: updated direction file with "Results" and "Analysis" sections filled in.

### 6. Document
- Write or update the direction file with full results and analysis.
- Increment `iteration_count` in the direction file header.
- Add one entry to `RESEARCH_LOG.md`: date, direction, outcome summary, PnL capture delta vs the **locked baseline** in the "Evaluation baseline v2" table below. Never delta against a self-set intermediate.
- If a working example script exists, ensure it runs end-to-end.
- Output: direction file complete, `RESEARCH_LOG.md` updated.

### 7. Reprioritize
- Re-read all direction files. Update priority ranking in `DIRECTIONS_INDEX.md` based on what was learned.
- Mark the completed direction as `[done]` or `[ongoing]` depending on whether more iterations are warranted.
- Output: `DIRECTIONS_INDEX.md` updated.

---

## Model Budget Rules

| Task | Model |
|---|---|
| Literature search, reading docs | haiku |
| Reasoning about approach, failure analysis, architecture decisions | opus |
| Implementation, code edits, experiment scripts | sonnet |
| Unsure about complexity | start with sonnet, escalate to opus only if stuck |

Minimize opus usage. Use it precisely for the moments that require deep reasoning, not for routine tasks.

---

## Invariants (Never Violate)

1. `pytest` must pass before and after every implementation step. If post-implementation tests fail, revert the change, log the failure in `RESEARCH_LOG.md`, increment `iteration_count`, and reprioritize. Do not leave tests broken.
2. Do not modify existing public interfaces without updating all callers and tests.
3. Each direction gets exactly one file under `autoresearch/directions/`.
4. Every experiment that produces a numeric result gets an entry in `RESEARCH_LOG.md`.
5. The evaluation protocol is `day_ahead_backtest` with MILP dispatch (v2, 2026-12-05). Do not change it mid-loop.
6. Simplicity first: prefer a working simple approach over a broken complex one.
7. **Baseline lock:** The locked baseline in the "Evaluation baseline v2" table below may only be appended to, never modified. All PnL deltas in `RESEARCH_LOG.md` are computed against it. If a new best is set, add a new row; do not overwrite the old ones.

---

## Plotting And Visual QA Requirements

Visual inspection is a first-class output of the research loop. Numeric metrics alone are not
sufficient, especially for forecast experiments where a single WAPE/MAE value hides horizon,
seasonal, and fold-level failure modes.

Creating extra plots is cheap compared with the human time saved during review. When in doubt,
save the additional diagnostic view. Prefer too many clearly named plots over a single overloaded
figure.

Default rule: if an experiment creates a figure, it must save that figure to disk and list the
saved path in the iteration summary. Use `matplotlib.use("Agg")` in experiment scripts that may
run headlessly. Close figures after saving to avoid leaking memory in long loops.

Use existing plotting functionality before writing custom plotting code:
- `ForecastValidator.plot_diagnostics()` for forecast diagnostics: WAPE over time, bias over
  time, residual distribution, residuals vs actual, and bias by horizon.
- `src/energy_trading/plot/plot_utils.py` for reusable plot styling and formatting helpers.
- `src/energy_trading/plot/analysis_plots.py`, `csv_plots.py`, and `portfolio_plots.py` for
  battery/optimization and CSV-result visualizations.
- Existing merit-order experiment scripts are acceptable templates for custom domain plots.

Minimum required forecast plots for every forecast experiment:
1. `plot_forecast_diagnostics.png` from `ForecastValidator.plot_diagnostics()` or an equivalent
   saved diagnostic figure.
2. Forecast-vs-actual time-series plots for at least the best, median, and worst WAPE folds.
3. WAPE or primary error metric by fold/date.
4. Residual or bias breakdown by horizon and by the most relevant calendar dimension
   (hour-of-day for intraday power/demand, day-of-week for demand, week/month for seasonal supply).
5. Scatter or hexbin of forecast vs actual for all validation points, unless the diagnostics plot
   already captures the same failure mode clearly.

Minimum required price/PnL plots for every price or dispatch experiment:
1. Forecast price vs actual price over representative folds.
2. Charge/discharge decision overlays or battery operation plots when dispatch is involved.
3. Cumulative PnL and per-fold PnL/capture ratio.

Every experiment summary must include a "Plots saved" list. If a required plot is skipped, the
summary must say why.

---

## Evaluation baseline v2 (as of 2026-12-05)

Protocol: `make benchmark` (`src/energy_trading/evaluation/day_ahead_backtest.py`). 365 delivery
days, 2024-10-01 to 2025-09-30, MILP dispatch of a 2 MWh / 1 MW, 90% round-trip battery, oracle
PnL 96,962 EUR. Capture = total realised PnL / total oracle PnL, 95% bootstrap CI over days.
Compare models by the paired daily PnL difference against the locked baseline, not by
overlapping capture intervals. Full write-up: `docs/benchmark.md`.

| Model | Capture (95% CI) | vs locked baseline (EUR/day, 95% CI) |
|---|---|---|
| Similar-day naive | 88.9% (87.3 to 90.5%) | ← locked baseline |
| XGBoost (300 trees, dense lags) | 87.7% (85.3 to 89.7%) | -3.4 (-9.7 to +2.1) |
| XGBoost + residual load lag 168 h | 87.1% (84.7 to 89.2%) | -4.9 (-11.4 to +0.6) |

A direction counts as an improvement only if its paired difference interval lies above zero.

## Evaluation Baseline (as of 2026-05-09), superseded

These numbers came from the evaluation with the bugs described in the 2026-12-05 entry of
`RESEARCH_LOG.md`. Kept as a record; do not compute deltas against them.

| Model | WAPE | PnL Capture Ratio |
|---|---|---|
| SeasonalNaive | 31.70% ± 17.19% | 74.25% (2,380.94 EUR) |
| XGBoost baseline | 24.26% ± 10.07% | 78.93% (2,565.09 EUR) |
| XGBoost + rolling features | 24.87% ± 10.03% | 85.76% (2,764.56 EUR) ← locked baseline |
| XGBoost + residual_load lag-168 | 24.xx% | **90.76% (2,913.91 EUR)** ← current best |

Under this old evaluation the locked baseline was 85.76% (2,764.56 EUR) and the best result 90.76%.
Perfect PnL upper bound: 3,210.39 EUR (100% capture).

---

## Active Research Direction

The single active direction is `directions/merit_order_modeling.md` — a causal pipeline that
forecasts generation by plant type and demand, then synthesises price via the empirical
merit-order curve. The direction has 12 prescribed iterations (one Sonnet subagent per iteration)
across four phases: analysis → generation forecasts → merit-order curve → stochastic extension.

Mandatory codebase scaffolding for this direction is prescribed in the direction file itself
(new packages: `merit_order/`, `forecast/models/linear/`, `analysis/`). Subagents must follow
the prescribed layout — do not invent new module structure mid-iteration.

**All 12 iterations will run unconditionally.** The causal direction's value is explainability
and extensibility, not solely raw PnL. There is no performance gate at any iteration — Phase D
(stochastic extension) follows Phase C regardless of deterministic results.

All previous directions are paused and may resume after merit_order_modeling completes.
---

## Stochastic Optimisation Formulation (canonical)

The correct non-anticipative formulation for a battery committing a full dispatch schedule
before observing which price scenario realises:

```
max  (1/S) * sum_s  sum_h  price[s,h] * (discharge[h] - charge[h])

subject to:
  charge[s,b,h]    == charge[0,b,h]    for all s > 0, b, h   ← non-anticipativity
  discharge[s,b,h] == discharge[0,b,h] for all s > 0, b, h
  indicator[s,b,h] == indicator[0,b,h] for all s > 0, b, h
  + standard battery constraints (SOC, power limits, mutual exclusion)
```

**Important:** because the objective is linear in prices and the schedule is shared, this is
exactly equivalent to optimising on the scenario-mean price trajectory, whatever the shape of the
scenario distribution. Iteration 3 of `spike_prediction_cvar` confirmed it numerically (0.000 EUR
difference). Scenarios only change the schedule when the objective is nonlinear in PnL (CVaR, see
`CVaRBatteryOptimizer`) or when decisions may branch as uncertainty resolves (scenario tree).

**Scenario tree (theoretical extension, not current focus):** a more general formulation allows
decisions to branch at time k as uncertainty resolves — scenarios share decisions for hours 0..k,
then diverge. This captures value-of-information but requires scenario clustering and branching
logic. Flag as a future research direction; do not implement in the current workstream.
