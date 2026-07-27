#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
RUN_ROOT="${CODET5_REPLICATION_ROOT:-$ROOT_DIR/work/codet5_small_postttt_grpo_replication_20260722}"
SOLUTIONS="${CODET5_REPLICATION_SOLUTIONS:-$ROOT_DIR/data/arc-agi-1-5_solutions.json}"
SEEDS="${CODET5_REPLICATION_SEEDS:-515152 515153}"

cd "$ROOT_DIR"

run_log_for_marker() {
  local marker="$1" report run_id run_log
  report="$(jq -r .report "$marker")"
  run_id="$(jq -r '.combinations[0].run_id' "$report")"
  run_log="$ROOT_DIR/run_logs/$run_id.json"
  [[ -s "$run_log" ]] || {
    echo "missing run log for $marker: $run_log" >&2
    return 1
  }
  printf '%s\n' "$run_log"
}

recover_marker() {
  local seed="$1" label="$2" marker="$3" report
  [[ -s "$marker" ]] && return 0
  report="$(find "$ROOT_DIR/test_reports" -maxdepth 1 -type f \
    -name "${RUN_ID:-codet5_small_postttt_grpo_replication_20260722}_${label}_seed${seed}_airv*.json" \
    -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
  if [[ -n "$report" && -s "$report" ]]; then
    "$PYTHON_BIN" - "$marker" "$label" "$report" <<'PY'
import json
from pathlib import Path
import sys

marker, label, report = sys.argv[1:]
Path(marker).write_text(json.dumps({"label": label, "report": report}, indent=2) + "\n")
PY
    echo "[$(date -Is)] recovered $marker from $report"
  fi
}

for seed in $SEEDS; do
  for label in control rl_250 rl_500; do
    marker="$RUN_ROOT/evals/${label}_seed${seed}.complete"
    recover_marker "$seed" "$label" "$marker"
    until [[ -s "$marker" ]]; do
      echo "[$(date -Is)] waiting for $marker"
      sleep 60
      recover_marker "$seed" "$label" "$marker"
    done
  done

  control_log="$(run_log_for_marker "$RUN_ROOT/evals/control_seed${seed}.complete")"
  rl250_log="$(run_log_for_marker "$RUN_ROOT/evals/rl_250_seed${seed}.complete")"
  rl500_log="$(run_log_for_marker "$RUN_ROOT/evals/rl_500_seed${seed}.complete")"
  "$PYTHON_BIN" scripts/analyze_codet5_grpo_candidate_ensemble.py \
    --run "control=$control_log" \
    --run "rl_250=$rl250_log" \
    --run "rl_500=$rl500_log" \
    --solutions "$SOLUTIONS" \
    --output "$RUN_ROOT/candidate_ensemble_seed${seed}.json" \
    > "$RUN_ROOT/candidate_ensemble_seed${seed}.log" 2>&1
  echo "[$(date -Is)] analyzed seed $seed"
done

echo "[$(date -Is)] all replication candidate ensembles complete"
