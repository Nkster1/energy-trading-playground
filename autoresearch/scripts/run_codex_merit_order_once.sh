#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

REPO="${MAIN_REPO_DEFAULT}"
CODEX_BIN="$HOME/.nvm/versions/node/v24.15.0/bin/codex"
PROMPT_FILE="$REPO/autoresearch/CODEX_MERIT_ORDER_SCHEDULED_PROMPT.md"
LOG_ROOT="$REPO/autoresearch/logs"
LOCK_DIR="/tmp/energy-trading-codex-merit-order.lock"
EXPECTED_DATE="2026-05-09"
CRON_MARKER="codex-autoresearch-20260509-1430"

export PATH="$HOME/.nvm/versions/node/v24.15.0/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

today="$(date '+%Y-%m-%d')"
if [[ "$today" != "$EXPECTED_DATE" ]]; then
  echo "Refusing to run: expected $EXPECTED_DATE, got $today"
  exit 0
fi

if [[ ! -x "$CODEX_BIN" ]]; then
  echo "Codex CLI not executable at $CODEX_BIN"
  exit 1
fi

if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "Prompt file missing: $PROMPT_FILE"
  exit 1
fi

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "Another Codex merit-order run appears to be active: $LOCK_DIR"
  exit 1
fi

cleanup() {
  rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup EXIT

remove_cron_entry() {
  local current_cron filtered_cron
  current_cron="$(mktemp)"
  filtered_cron="$(mktemp)"

  if crontab -l > "$current_cron" 2>/dev/null; then
    grep -v "$CRON_MARKER" "$current_cron" > "$filtered_cron" || true
    crontab "$filtered_cron" 2>/dev/null || true
  fi

  rm -f "$current_cron" "$filtered_cron"
}

timestamp="$(date '+%Y%m%d_%H%M%S')"
run_dir="$LOG_ROOT/codex_merit_order_$timestamp"
mkdir -p "$run_dir"

{
  echo "Started: $(date '+%Y-%m-%d %H:%M:%S %Z %z')"
  echo "Repo: $REPO"
  echo "Codex: $CODEX_BIN"
  echo "Prompt: $PROMPT_FILE"
} > "$run_dir/run.log"

cd "$REPO"

set +e
"$CODEX_BIN" \
  -s workspace-write \
  -a never \
  -C "$REPO" \
  exec \
  --json \
  --output-last-message "$run_dir/final_message.txt" \
  - \
  < "$PROMPT_FILE" \
  > "$run_dir/events.jsonl" \
  2> "$run_dir/stderr.log"
status=$?
set -e

{
  echo "Finished: $(date '+%Y-%m-%d %H:%M:%S %Z %z')"
  echo "Exit status: $status"
} >> "$run_dir/run.log"

remove_cron_entry

exit "$status"
