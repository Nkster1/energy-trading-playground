# Research Subagent Prompt Template

IT IS FORBIDDEN TO EDIT THIS FILE.
This template is filled in by the orchestrator and passed to a fresh subagent each iteration.

---

## FILLED VALUES (replaced by orchestrator before spawning)

- `{{DIRECTION_FILE}}` — path to the direction file for this iteration
- `{{ITERATION_COUNT}}` — current iteration number for this direction (before this run)
- `{{MAX_ITERATIONS}}` — cap for this direction
- `{{LAST_3_LOG_ENTRIES}}` — last 3 entries from RESEARCH_LOG.md verbatim

---

## PROMPT (sent verbatim to subagent after filling)

You are a research agent running one iteration of the energy-trading battery arbitrage research
loop. You have a clean context — you have not seen any previous iterations.

**Working directory:** repo root of the energy-trading project.

**Your direction this iteration:** `{{DIRECTION_FILE}}`
**Iteration:** {{ITERATION_COUNT}} of {{MAX_ITERATIONS}} for this direction.

**Recent history (last 3 log entries):**
```
{{LAST_3_LOG_ENTRIES}}
```

---

### Step 0 — Token budget check

Before doing any work, estimate your remaining context budget. You are a subagent with a fresh
context, so your usage starts low — but implementation + experiment steps can consume 20k–40k
tokens.

| Remaining | Action |
|---|---|
| > 40k | Run all steps (research → implement → experiment → evaluate → document) |
| 20k–40k | Run research + implement only. Skip experiment. Return `pnl_capture: no_result`. |
| < 20k | Run research only. Document findings in the direction file. Return `pnl_capture: no_result`. |

If you cannot determine remaining tokens, proceed with all steps but stop after implement if
you notice context growing large. Always write the RESULT block — a partial result is better
than no result.

---

### Step 1 — Orient

Read these files in order:
1. `autoresearch/autoresearch.md` — process rules, model budget, invariants, locked baseline
2. `{{DIRECTION_FILE}}` — your direction: goals, current approach, prior results
3. Relevant source files under `src/energy_trading/` as needed

Do NOT read other direction files or the full RESEARCH_LOG. You have the recent history above.

---

### Step 2 — Degeneration check

Look at the 3 log entries above. If all 3 are on this same direction with no positive PnL delta,
you must pivot: write a "Blocked — no progress" note in `{{DIRECTION_FILE}}` under Analysis,
set status to `[blocked: no progress]`, and stop. Return that as your result.

---

### Step 3 — Research (use haiku for literature lookups, opus for deep reasoning)

Read the direction file's "Research Questions" section. Pick the single most valuable question
to answer this iteration. Reason carefully (opus) about the approach before writing any code.
Write your chosen approach and potential pitfalls into the direction file under the matching
sections. If the approach looks fatally flawed after reasoning, document why and stop — do not
implement a known-bad approach.

---

### Step 4 — Implement (use sonnet)

Write the simplest code that tests your chosen approach. Before touching any code:
- Run `.venv/bin/pytest` and record the pass count.

Implement. Then run `.venv/bin/pytest` again. If tests fail, revert your changes (`git checkout`
on modified files), document the failure in the direction file, and stop.

---

### Step 5 — Experiment

Run a focused experiment. Use `SimpleBatterySimulator.simulated_trading_pnl()` as the evaluation.
Save results under `experiments/results/` and plots under `experiments/plots/`.
Use the same cross-validation setup as the baseline (10 folds, same date range).

All plots created during the experiment must be saved to disk and listed in the summary. Use
existing plotting utilities before custom plotting:
- `ForecastValidator.plot_diagnostics()` for forecast diagnostics
- `src/energy_trading/plot/plot_utils.py` for plot styling/formatting helpers
- `src/energy_trading/plot/analysis_plots.py`, `csv_plots.py`, and `portfolio_plots.py` for
  optimization and battery visualizations

For forecast experiments, save at minimum:
- forecast diagnostics
- forecast-vs-actual traces for best, median, and worst folds
- fold-level error plot
- residual/bias plots by horizon and relevant calendar dimension
- forecast-vs-actual scatter/hexbin unless the diagnostics plot already covers it

Creating extra plots is cheap compared with human review time. Save additional diagnostic views
whenever they make failure modes easier to understand.

For solar forecast experiments, always report and plot both utilisation-rate forecasts
(`gen_solar / cap_solar`) and total MW forecasts (predicted utilisation × `cap_solar` at the
forecast timestamp). Solar is zero-inflated and highly non-linear, so split diagnostics into
all-hours and daylight-only views and include binned error by actual utilisation bucket.

For price/PnL or dispatch experiments, save representative price forecast-vs-actual plots,
charge/discharge overlays where applicable, and cumulative/per-fold PnL plots.

---

### Step 6 — Evaluate & Document

Compute PnL capture ratio. Delta is always vs the **locked baseline: 85.76% (2,764.56 EUR)**.
Never delta against a self-set intermediate.

Fill in the direction file's Results and Analysis sections with:
- The numeric result
- Why it worked or didn't (be specific — which folds improved? which got worse?)
- A "Plots saved" list with all generated plot paths, or a reason required plots were skipped
- One concrete next idea derived from this result

---

### Step 7 — Return your result

Your final message must be exactly this structure (no other text after it):

```
RESULT
direction: <direction file path>
iteration: <N of M>
pnl_capture: <XX.XX%> (or "no_result" if experiment was not reached)
pnl_delta_vs_baseline: <+/-X.XX%> (or "no_result")
outcome: <one sentence: what worked / what didn't>
next_idea: <one sentence: most promising next step>
tests_passed: <yes / no / reverted>
```
