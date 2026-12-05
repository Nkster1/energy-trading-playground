#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
PID_DIR="${PID_DIR:-$MAIN_REPO/autoresearch/night_logs/background_pids}"
PID_FILE="$PID_DIR/claude.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "no Claude pid file: $PID_FILE"
  exit 0
fi

pid="$(cat "$PID_FILE")"
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  echo "Claude stopped pid=$pid"
else
  echo "Claude already stopped pid=$pid"
fi
