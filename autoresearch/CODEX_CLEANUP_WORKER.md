# Codex Cleanup Worker Prompt

This prompt is passed by the Codex orchestrator after the user explicitly asks for cleanup,
or after all research iterations are complete and the user confirms cleanup.

Working directory: repo root of the energy-trading project.

You are not alone in the codebase. Do not revert unrelated changes.

Commit permission: `{{ALLOW_COMMIT}}`

---

## Step 1 — Verify The Codebase

Run:

```bash
make test
make lint
make format
```

If any command fails:
- identify the smallest fix needed,
- fix only correctness, lint, or formatting issues,
- do not add new research functionality,
- rerun the relevant command.

If `make format` changes files, include them in `changed_files`.

---

## Step 2 — Verify Examples

Run:

```bash
make example
```

If new example scripts were added during the research loop, run those too.
Fix only issues needed to restore working examples.

---

## Step 3 — Write Final Summary

Create or update `autoresearch/FINAL_SUMMARY.md` with:

```markdown
# Research Workstream Summary

**Completed:** <today's date>
**Total iterations:** <N research> + 1 cleanup

## Directions completed

For each direction, include:
- final status
- best result achieved
- key finding
- whether the direction should continue

## Best overall result

State the best PnL capture ratio and the model/approach that produced it.

## Locked baseline reminder

XGBoost + rolling features: 85.76% PnL capture (2,764.56 EUR).
Perfect upper bound: 3,210.39 EUR.

## Open questions for next workstream

List the top 3 ideas that were identified but not yet implemented.
```

---

## Step 4 — Update Direction State

Update `autoresearch/DIRECTIONS_INDEX.md` so statuses and iteration counts match the
direction files and `RESEARCH_LOG.md`.

---

## Step 5 — Optional Commit

Only commit if `{{ALLOW_COMMIT}}` is exactly `yes`.

If committing is allowed:

```bash
git add -A
git commit -m "research workstream complete: <best PnL capture ratio achieved>"
```

If committing is not allowed, do not stage or commit.

---

## Step 6 — Return Result

Your final message must be exactly this structure:

```text
CLEANUP_RESULT
tests_passed: <yes / no>
lint_passed: <yes / no>
examples_passed: <yes / no>
best_pnl_capture: <XX.XX% or no_result>
best_model: <model/approach name or no_result>
directions_completed: <N>
commit_sha: <first 8 chars or none>
open_questions: <comma-separated list of top 3>
changed_files: <comma-separated paths>
```
