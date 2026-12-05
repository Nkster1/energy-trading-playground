# Deprecated Worktree Runbook

This file is deprecated. Do not use the worktree launch scripts for the next run.

Use the single-workspace markdown handoff instead:

```text
autoresearch/CLAUDE_SINGLE_WORKSPACE_INSTRUCTIONS.md
```

Run Claude Code in the main workspace:

```text
<projects>/energy-trading
```

Ignore:

```text
<projects>/energy-trading-codex
<projects>/energy-trading-claude
```

The rest of this file is retained only as historical context for the abandoned worktree setup.

---

## Worktrees

- Main/reference: `<projects>/energy-trading`
- Active Claude lane: `<projects>/energy-trading-claude`
- Inactive Codex lane: `<projects>/energy-trading-codex`

The bootstrap script copies the current autoresearch context, untracked merit-order code, experiment scripts, selected results, and data links into the sibling worktrees. Only the Claude worktree should be run.

## Active Ownership

Claude Code owns:
- implementation-heavy POCs
- critical review
- model design
- experiment planning
- docs/research notes
- focused tests
- saved plots and result artifacts

Claude must not auto-merge, rebase, delete files, or edit the main/Codex worktrees.

## One-Time Bootstrap

From the main worktree:

```bash
./autoresearch/scripts/bootstrap_night_worktrees.sh
```

This does not start any loop.

## Start Overnight Runs

Run Claude Code directly:

```bash
cd <projects>/energy-trading-claude
./autoresearch/scripts/run_claude_night.sh
```

Optional limits:

```bash
CLAUDE_MAX_BUDGET_USD=10 MAX_TASKS=2 ./autoresearch/scripts/run_claude_night.sh
```

If you want it detached, use the Claude-only background launcher:

```bash
./autoresearch/scripts/start_claude_night_background.sh
```

Stop background runs if needed:

```bash
./autoresearch/scripts/stop_claude_night_background.sh
```

## Status

From any worktree:

```bash
./autoresearch/scripts/night_status.sh
```

Logs are written under:

- `autoresearch/agent_runs/claude/<timestamp>/...`
- `autoresearch/night_logs/...`

These paths are ignored by git. If a run produces important notes, promote them into `docs/research_notes/` or an experiment result folder.

## Morning Integration

Inspect the Claude lane:

```bash
git -C <projects>/energy-trading-claude status --short
```

Review code and docs first, then cherry-pick or manually merge useful work into main.

## Safety Rules

- No autonomous commits by default.
- No autonomous merge/rebase/delete.
- No edits to `autoresearch/RESEARCH_LOG.md`, `autoresearch/DIRECTIONS_INDEX.md`, or `autoresearch/directions/*.md` unless a task explicitly says so.
- Each task must write its own `result.md`.
- Plots from experiments must be saved, not only displayed.
- Keep terminal output short; save details to files.
