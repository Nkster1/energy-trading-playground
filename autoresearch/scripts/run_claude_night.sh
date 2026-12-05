#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

WORKTREE="${CLAUDE_WORKTREE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
CLAUDE_BIN="${CLAUDE_BIN:-$HOME/.local/bin/claude}"
VENV_PATH="${VENV_PATH:-$MAIN_REPO/.venv}"
QUEUE_DIR="$WORKTREE/autoresearch/night_queue/claude"
BASE_PROMPT="$WORKTREE/autoresearch/night_queue/CLAUDE_NIGHT_AGENT_PROMPT.md"
RUN_ROOT="$WORKTREE/autoresearch/agent_runs/claude/$(date '+%Y%m%d_%H%M%S')"
LOG_DIR="$WORKTREE/autoresearch/night_logs"
MAX_TASKS="${MAX_TASKS:-0}"
CLAUDE_MAX_BUDGET_USD="${CLAUDE_MAX_BUDGET_USD:-20}"

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

if [[ ! -x "$CLAUDE_BIN" ]]; then
  echo "Claude binary not executable: $CLAUDE_BIN" >&2
  exit 1
fi

if [[ ! -d "$QUEUE_DIR" ]]; then
  echo "Queue missing: $QUEUE_DIR" >&2
  exit 1
fi

mkdir -p "$RUN_ROOT" "$LOG_DIR"

if [[ -f "$VENV_PATH/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_PATH/bin/activate"
fi

cd "$WORKTREE"

summary="$LOG_DIR/claude_night_$(basename "$RUN_ROOT").log"
{
  echo "started=$(date '+%Y-%m-%d %H:%M:%S %Z %z')"
  echo "worktree=$WORKTREE"
  echo "queue=$QUEUE_DIR"
  echo "run_root=$RUN_ROOT"
  echo "budget_usd=$CLAUDE_MAX_BUDGET_USD"
} > "$summary"

task_count=0
for task_file in "$QUEUE_DIR"/*.md; do
  [[ -f "$task_file" ]] || continue
  task_count=$((task_count + 1))
  if [[ "$MAX_TASKS" != "0" && "$task_count" -gt "$MAX_TASKS" ]]; then
    break
  fi

  task_id="$(basename "$task_file" .md)"
  task_run_dir="$RUN_ROOT/$task_id"
  mkdir -p "$task_run_dir"
  prompt_file="$task_run_dir/prompt.md"

  {
    cat "$BASE_PROMPT"
    printf '\n\n# Assigned Task\n\n'
    cat "$task_file"
    printf '\n\n# Runner-Provided Paths\n\n'
    printf 'Run directory: `%s`\n' "$task_run_dir"
    printf 'Write the required result file to: `%s/result.md`\n' "$task_run_dir"
  } > "$prompt_file"

  echo "task_start=$task_id $(date '+%Y-%m-%d %H:%M:%S %Z %z')" | tee -a "$summary"

  prompt_content="$(cat "$prompt_file")"
  set +e
  "$CLAUDE_BIN" \
    --print \
    --permission-mode auto \
    --max-budget-usd "$CLAUDE_MAX_BUDGET_USD" \
    "$prompt_content" \
    > "$task_run_dir/stdout.log" \
    2> "$task_run_dir/stderr.log"
  status=$?
  set -e

  git -C "$WORKTREE" status --short > "$task_run_dir/git_status_after.txt" 2>&1 || true
  echo "$status" > "$task_run_dir/exit_code.txt"
  echo "task_done=$task_id status=$status $(date '+%Y-%m-%d %H:%M:%S %Z %z')" | tee -a "$summary"
done

{
  echo "finished=$(date '+%Y-%m-%d %H:%M:%S %Z %z')"
  echo "final_status_file=$RUN_ROOT"
} >> "$summary"

echo "Claude night queue finished. Run root: $RUN_ROOT"
