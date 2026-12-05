#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
PID_DIR="${PID_DIR:-$MAIN_REPO/autoresearch/night_logs/background_pids}"

if [[ ! -d "$PID_DIR" ]]; then
  echo "no pid directory: $PID_DIR"
  exit 0
fi

for pid_file in "$PID_DIR"/*.pid; do
  [[ -f "$pid_file" ]] || continue
  name="$(basename "$pid_file" .pid)"
  pid="$(cat "$pid_file")"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "$name stopped pid=$pid"
  else
    echo "$name already stopped pid=$pid"
  fi
done
