#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

echo "Deprecated: dual Codex/Claude tmux runs are disabled." >&2
echo "Use ./autoresearch/scripts/run_claude_night.sh or ./autoresearch/scripts/start_claude_night_background.sh instead." >&2
exit 1

SESSION="${SESSION:-energy-night}"
CODEX_WORKTREE="${CODEX_WORKTREE:-${MAIN_REPO_DEFAULT}-codex}"
CLAUDE_WORKTREE="${CLAUDE_WORKTREE:-${MAIN_REPO_DEFAULT}-claude}"
CODEX_MAX_TASKS="${CODEX_MAX_TASKS:-0}"
CLAUDE_MAX_TASKS="${CLAUDE_MAX_TASKS:-0}"
CLAUDE_MAX_BUDGET_USD="${CLAUDE_MAX_BUDGET_USD:-20}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is not installed or not on PATH" >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  echo "Attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" -n codex
tmux send-keys -t "$SESSION:codex" "cd $CODEX_WORKTREE" C-m
tmux send-keys -t "$SESSION:codex" "MAX_TASKS=$CODEX_MAX_TASKS ./autoresearch/scripts/run_codex_night.sh" C-m

tmux new-window -t "$SESSION" -n claude
tmux send-keys -t "$SESSION:claude" "cd $CLAUDE_WORKTREE" C-m
tmux send-keys -t "$SESSION:claude" "MAX_TASKS=$CLAUDE_MAX_TASKS CLAUDE_MAX_BUDGET_USD=$CLAUDE_MAX_BUDGET_USD ./autoresearch/scripts/run_claude_night.sh" C-m

tmux select-window -t "$SESSION:codex"

echo "started tmux session: $SESSION"
echo "attach with: tmux attach -t $SESSION"
