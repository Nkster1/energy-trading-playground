# Scheduled Codex Autoresearch Run — Merit Order Only

You are running from a cron-triggered, unattended Codex CLI session.

Run exactly one autoresearch iteration.

Hard constraints:
- Focus only on `autoresearch/directions/merit_order_modeling.md`.
- Continue from the current `iteration_count` in that file at runtime.
- Do not start over.
- Continue through iteration 12. Do not stop after deterministic iter 9; stochastic iter 10-12 is
  mandatory.
- Do not work on paused or completed directions unless the merit-order direction file explicitly
  instructs that they should resume.
- Do not run cleanup.
- Do not commit.
- Do not ask the user questions; if blocked, write a clear state entry and stop.
- Do not perform destructive git operations.
- Do not use external network access unless it is already available without approval and is truly
  necessary for the selected merit-order iteration.

Use `autoresearch/CODEX_INVOKE.md` as the orchestration contract.

Preferred execution:
1. Act as the orchestrator from `autoresearch/CODEX_INVOKE.md`.
2. Fill `autoresearch/CODEX_RESEARCH_WORKER.md`.
3. Spawn one fresh worker subagent if this Codex runtime exposes worker subagents.
4. Wait for the worker.
5. Review the result and perform orchestrator-owned state updates:
   - append `autoresearch/RESEARCH_LOG.md`,
   - increment `iteration_count` in `autoresearch/directions/merit_order_modeling.md`,
   - update status in the direction file and `autoresearch/DIRECTIONS_INDEX.md` if needed.

Fallback execution:
If this non-interactive Codex CLI runtime does not expose subagent spawning, execute the filled
worker prompt yourself in the main session, then perform the same orchestrator-owned state updates.
Preserve the separation of responsibilities in the files: worker-style edits first, state updates
after the result is known.

Current handoff context as of scheduling on 2026-05-09 11:42 CEST:
- Active direction: `autoresearch/directions/merit_order_modeling.md`
- Direction status: `[todo]`
- Direction iteration count: `0`
- Direction max iterations: `12`
- Locked baseline: 85.76% PnL capture, 2,764.56 EUR
- Current best: 90.76% PnL capture from XGBoost + residual_load lag-168
- The first merit-order iteration is descriptive historical analysis:
  - monthly mean generation per plant type, 2015-2025,
  - capacity evolution per plant type,
  - utilisation rate `gen_X / cap_X`,
  - outputs under `experiments/results/merit_order_iter01_historical_analysis/{timestamp}/`
    and `experiments/plots/merit_order_iter01/`.

At runtime, re-read all source-of-truth files. If any of the handoff context above has changed,
trust the files over this snapshot.

If the runtime state is iteration 7, include solar as a Ridge-vs-RF control arm:
- solar target: `gen_solar / cap_solar`
- report and plot solar both as utilisation and as total MW
- wind targets: absolute MW
- demand target: `demand_relative`
- only switch a downstream target to RF where it clearly beats Ridge on metrics and visual diagnostics.

Before editing:
- Run `git status --short`.
- Treat unrelated dirty files as user-owned.
- Do not revert unrelated changes.

Testing:
- Run the relevant baseline test command before implementation if feasible.
- Run focused tests after implementation.
- If the selected iteration is descriptive and test runtime would dominate the iteration, document
  the exact test choice and reason.

Complexity:
- Before XGBoost, quantile models, scenario generation, or MIP loops, estimate complexity:
  targets × quantiles × folds × horizons × scenarios × model cost.
- Prefer small POC first. XGBoost can run long; do not launch maximal experiments unless needed.
- For stochasticity, brainstorm branches privately, then write only chosen approach, rejected
  alternatives, and runtime reason.

Plotting:
- Save every figure created by the iteration.
- Forecast iterations must save forecast diagnostics, best/median/worst fold forecast-vs-actual
  plots, fold-level error plots, residual/bias diagnostics by horizon and relevant calendar
  dimension, and a forecast-vs-actual scatter/hexbin unless already covered.
- Prefer `ForecastValidator.plot_diagnostics()` and `src/energy_trading/plot/` helpers before
  writing custom plotting code.
- Include a "Plots saved" list in the direction-file update and final response.

Final response:
Be terse. Report selected iteration, changed files, tests/experiments, result, next action.
