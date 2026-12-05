#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
CODEX_WORKTREE="${CODEX_WORKTREE:-${MAIN_REPO_DEFAULT}-codex}"
CLAUDE_WORKTREE="${CLAUDE_WORKTREE:-${MAIN_REPO_DEFAULT}-claude}"
PID_DIR="${PID_DIR:-$MAIN_REPO/autoresearch/night_logs/background_pids}"
SHOW_CODEX="${SHOW_CODEX:-0}"

show_repo() {
  local name="$1"
  local path="$2"
  echo
  echo "== $name: $path =="
  if [[ ! -d "$path/.git" && ! -f "$path/.git" ]]; then
    echo "missing worktree"
    return
  fi
  git -C "$path" branch --show-current || true
  git -C "$path" status --short || true
  if [[ -d "$path/autoresearch/night_logs" ]]; then
    echo "latest night logs:"
    find "$path/autoresearch/night_logs" -type f ! -path "*/background_pids/*" -print | sort | tail -5 || true
  fi
  if [[ -d "$path/autoresearch/agent_runs" ]]; then
    echo "latest result files:"
    find "$path/autoresearch/agent_runs" -name result.md -print | sort | tail -5 || true
  fi
}

show_repo "main" "$MAIN_REPO"
show_repo "claude" "$CLAUDE_WORKTREE"
if [[ "$SHOW_CODEX" == "1" ]]; then
  show_repo "codex-inactive" "$CODEX_WORKTREE"
fi

if [[ -d "$PID_DIR" ]]; then
  echo
  echo "== background pids: $PID_DIR =="
  for pid_file in "$PID_DIR"/claude.pid; do
    [[ -f "$pid_file" ]] || continue
    name="$(basename "$pid_file" .pid)"
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "$name running pid=$pid"
    else
      echo "$name not running pid=$pid"
    fi
  done
  if [[ "$SHOW_CODEX" == "1" && -f "$PID_DIR/codex.pid" ]]; then
    pid="$(cat "$PID_DIR/codex.pid")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "codex-inactive running pid=$pid"
    else
      echo "codex-inactive not running pid=$pid"
    fi
  fi
fi
