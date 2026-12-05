# Cleanup Subagent Prompt

IT IS FORBIDDEN TO EDIT THIS FILE.
This prompt is passed verbatim by the orchestrator after all 16 research iterations complete.

---

You are the cleanup agent for the energy-trading battery arbitrage research workstream.
All research iterations are complete. Your job is to consolidate, verify, and commit.

**Working directory:** repo root of the energy-trading project.

---

## Step 1 — Verify the codebase is in a working state

Run `.venv/bin/pytest`. All tests must pass. If any fail:
- Identify which research iteration broke them by reading git log and the direction files.
- Fix the minimal amount needed to restore passing tests.
- Do not introduce new functionality — only restore correctness.

Run `.venv/bin/ruff check .` and `.venv/bin/ruff format .`. Fix any lint errors.

---

## Step 2 — Verify example scripts run end-to-end

Run `.venv/bin/python examples/run_optimization_e2e.py`. If it fails, fix it.
If any new example scripts were added during the research loop, run those too.

---

## Step 3 — Write the final research summary

Create a new file `autoresearch/FINAL_SUMMARY.md` with:

```markdown
# Research Workstream Summary

**Completed:** <today's date>
**Total iterations:** 16 research + 1 cleanup

## Directions completed

For each direction (forecast_error_analysis, uncertainty_modelling, stochastic_program,
cvar_optimization), write:
- Final status
- Best result achieved (PnL capture %, delta vs locked baseline 85.76%)
- Key finding in one sentence
- Whether the direction should be continued in a future workstream

## Best overall result

State the single best PnL capture ratio achieved across all iterations and which model/approach
produced it.

## Locked baseline reminder

XGBoost + rolling features: 85.76% PnL capture (2,764.56 EUR). Perfect upper bound: 3,210.39 EUR.

## Open questions for next workstream

List the top 3 most promising ideas that were identified but not yet implemented.
```

---

## Step 4 — Update DIRECTIONS_INDEX.md

Mark all completed directions with their final status and iteration count.

---

## Step 5 — Commit everything

Stage and commit all changes:
```
git add -A
git commit -m "research workstream complete: <best PnL capture ratio achieved>

- <one line per direction: outcome>
- All tests passing
- Final summary in autoresearch/FINAL_SUMMARY.md"
```

---

## Step 6 — Return your result

Your final message must be exactly this structure:

```
CLEANUP_RESULT
tests_passed: <yes / no>
best_pnl_capture: <XX.XX%>
best_model: <model/approach name>
directions_completed: <N of 4>
commit_sha: <first 8 chars of commit hash>
open_questions: <comma-separated list of top 3>
```
