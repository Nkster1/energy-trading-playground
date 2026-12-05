#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

echo "Deprecated: dual Codex/Claude background runs are disabled." >&2
echo "Use ./autoresearch/scripts/start_claude_night_background.sh instead." >&2
exit 1

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
CODEX_WORKTREE="${CODEX_WORKTREE:-${MAIN_REPO_DEFAULT}-codex}"
CLAUDE_WORKTREE="${CLAUDE_WORKTREE:-${MAIN_REPO_DEFAULT}-claude}"
CODEX_MAX_TASKS="${CODEX_MAX_TASKS:-0}"
CLAUDE_MAX_TASKS="${CLAUDE_MAX_TASKS:-0}"
CLAUDE_MAX_BUDGET_USD="${CLAUDE_MAX_BUDGET_USD:-20}"
PID_DIR="${PID_DIR:-$MAIN_REPO/autoresearch/night_logs/background_pids}"
STAMP="$(date '+%Y%m%d_%H%M%S')"

mkdir -p "$PID_DIR"

start_lane() {
  local name="$1"
  local worktree="$2"
  local pid_file="$PID_DIR/$name.pid"
  shift 2

  if [[ -f "$pid_file" ]]; then
    local existing_pid
    existing_pid="$(cat "$pid_file")"
    if kill -0 "$existing_pid" 2>/dev/null; then
      echo "$name already running pid=$existing_pid" >&2
      return 1
    fi
  fi

  mkdir -p "$worktree/autoresearch/night_logs"
  local log_file="$worktree/autoresearch/night_logs/${name}_background_$STAMP.log"

  (
    cd "$worktree"
    nohup "$@" > "$log_file" 2>&1 &
    echo $! > "$pid_file"
  )

  echo "$name started pid=$(cat "$pid_file") log=$log_file"
}

start_lane codex "$CODEX_WORKTREE" env MAX_TASKS="$CODEX_MAX_TASKS" ./autoresearch/scripts/run_codex_night.sh
start_lane claude "$CLAUDE_WORKTREE" env MAX_TASKS="$CLAUDE_MAX_TASKS" CLAUDE_MAX_BUDGET_USD="$CLAUDE_MAX_BUDGET_USD" ./autoresearch/scripts/run_claude_night.sh

echo "background lanes started"
echo "status: $MAIN_REPO/autoresearch/scripts/night_status.sh"
