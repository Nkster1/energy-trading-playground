#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
CLAUDE_WORKTREE="${CLAUDE_WORKTREE:-${MAIN_REPO_DEFAULT}-claude}"
CLAUDE_MAX_TASKS="${CLAUDE_MAX_TASKS:-0}"
CLAUDE_MAX_BUDGET_USD="${CLAUDE_MAX_BUDGET_USD:-20}"
PID_DIR="${PID_DIR:-$MAIN_REPO/autoresearch/night_logs/background_pids}"
STAMP="$(date '+%Y%m%d_%H%M%S')"
PID_FILE="$PID_DIR/claude.pid"

mkdir -p "$PID_DIR" "$CLAUDE_WORKTREE/autoresearch/night_logs"

if [[ -f "$PID_FILE" ]]; then
  existing_pid="$(cat "$PID_FILE")"
  if kill -0 "$existing_pid" 2>/dev/null; then
    echo "Claude already running pid=$existing_pid" >&2
    exit 1
  fi
fi

log_file="$CLAUDE_WORKTREE/autoresearch/night_logs/claude_background_$STAMP.log"

(
  cd "$CLAUDE_WORKTREE"
  nohup env MAX_TASKS="$CLAUDE_MAX_TASKS" CLAUDE_MAX_BUDGET_USD="$CLAUDE_MAX_BUDGET_USD" \
    ./autoresearch/scripts/run_claude_night.sh > "$log_file" 2>&1 &
  echo $! > "$PID_FILE"
)

echo "claude started pid=$(cat "$PID_FILE") log=$log_file"
echo "status: $MAIN_REPO/autoresearch/scripts/night_status.sh"
