#!/usr/bin/env bash
MAIN_REPO_DEFAULT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" worktree list --porcelain | awk 'NR==1{print $2}')"
set -euo pipefail

MAIN_REPO="${MAIN_REPO:-${MAIN_REPO_DEFAULT}}"
CODEX_WORKTREE="${CODEX_WORKTREE:-${MAIN_REPO_DEFAULT}-codex}"
CLAUDE_WORKTREE="${CLAUDE_WORKTREE:-${MAIN_REPO_DEFAULT}-claude}"

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -e "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    rsync -a "$src" "$dst"
  fi
}

copy_dir_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -d "$src" ]]; then
    mkdir -p "$dst"
    rsync -a "$src"/ "$dst"/
  fi
}

link_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -e "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    ln -sfn "$src" "$dst"
  fi
}

bootstrap_one() {
  local wt="$1"
  local lane="$2"

  if [[ ! -d "$wt" ]]; then
    echo "missing worktree: $wt" >&2
    exit 1
  fi

  echo "bootstrapping $lane: $wt"

  copy_if_exists "$MAIN_REPO/.gitignore" "$wt/.gitignore"
  copy_if_exists "$MAIN_REPO/AGENTS.md" "$wt/AGENTS.md"
  copy_if_exists "$MAIN_REPO/CLAUDE.md" "$wt/CLAUDE.md"

  copy_dir_if_exists "$MAIN_REPO/autoresearch" "$wt/autoresearch"
  if [[ -d "$MAIN_REPO/autoresearch/night_queue" ]]; then
    mkdir -p "$wt/autoresearch/night_queue"
    rsync -a --delete "$MAIN_REPO/autoresearch/night_queue"/ "$wt/autoresearch/night_queue"/
  fi

  copy_dir_if_exists "$MAIN_REPO/src/energy_trading/analysis" "$wt/src/energy_trading/analysis"
  copy_dir_if_exists "$MAIN_REPO/src/energy_trading/forecast/models/linear" "$wt/src/energy_trading/forecast/models/linear"
  copy_dir_if_exists "$MAIN_REPO/src/energy_trading/merit_order" "$wt/src/energy_trading/merit_order"

  copy_if_exists "$MAIN_REPO/tests/test_analysis_generation_profiles.py" "$wt/tests/test_analysis_generation_profiles.py"
  copy_if_exists "$MAIN_REPO/tests/test_merit_order_supply_stack.py" "$wt/tests/test_merit_order_supply_stack.py"
  copy_if_exists "$MAIN_REPO/tests/test_merit_order_price_synthesis.py" "$wt/tests/test_merit_order_price_synthesis.py"
  copy_if_exists "$MAIN_REPO/tests/test_ridge_forecaster.py" "$wt/tests/test_ridge_forecaster.py"
  copy_if_exists "$MAIN_REPO/tests/test_random_forest_forecaster.py" "$wt/tests/test_random_forest_forecaster.py"

  mkdir -p "$wt/experiments/results" "$wt/docs/research_notes"
  rsync -a "$MAIN_REPO"/experiments/merit_order_iter*.py "$wt/experiments"/ 2>/dev/null || true
  copy_dir_if_exists "$MAIN_REPO/experiments/results" "$wt/experiments/results"
  copy_dir_if_exists "$MAIN_REPO/data/assumptions" "$wt/data/assumptions"

  mkdir -p "$wt/data/market"
  link_if_exists "$MAIN_REPO/data/market/DE_LU_market_data_20150101_20251001.parquet" "$wt/data/market/DE_LU_market_data_20150101_20251001.parquet"

  chmod +x "$wt"/autoresearch/scripts/*.sh 2>/dev/null || true

  mkdir -p "$wt/autoresearch/night_logs"
  git -C "$wt" status --short > "$wt/autoresearch/night_logs/bootstrap_${lane}_status.txt" 2>&1 || true
}

bootstrap_one "$CODEX_WORKTREE" "codex"
bootstrap_one "$CLAUDE_WORKTREE" "claude"

echo "bootstrap complete"
