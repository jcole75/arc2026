#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="local_arc1_easy_w256_cooperative_r2lm_balanced6k_20260721"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_6000}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CONFIG_NAME="cfg_local_arc1_easy_support_w256_cooperative_r2lm_eval"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-512}"
DIAG_ROOT="$GROUP_ROOT/ema_step_6000/airv32_policy_diagnostic"
LEARNED_ROOT="$GROUP_ROOT/ema_step_6000/learned_airv32"
WANDB_PROJECT="arc2026-drm-local-architecture"
WANDB_RUN_NAME="cooperative-r2lm-w256-balanced-routes-arc1easy-6k"
WANDB_RUN_ID="coopr2lmbalw256arc1easy6k20260721"

mkdir -p "$DIAG_ROOT/.locks"
exec 9>"$DIAG_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[airv32-policy] another worker owns $DIAG_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$DIAG_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_metrics() {
  local root="$1" metrics diagnostics
  metrics="$root/step_6000/metrics.json"
  diagnostics="$root/step_6000/evaluators/ARC/candidate_diagnostics.json"
  [[ -s "$metrics" && -s "$diagnostics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$diagnostics" "$CHECKPOINT" <<'PY'
import json, math, sys
from pathlib import Path

metrics = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
diagnostics = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
assert metrics["checkpoint"] == sys.argv[3]
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(metrics["metrics"][key]))
assert len(diagnostics["queries"]) == 24
PY
}

run_eval() {
  local label="$1"
  shift
  local output="$DIAG_ROOT/$label"
  if validate_metrics "$output"; then
    echo "[airv32-policy] policy=$label already complete"
    return
  fi
  echo "[airv32-policy] $(date -Is) starting policy=$label"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" "$@"
  validate_metrics "$output"
  echo "[airv32-policy] $(date -Is) finished policy=$label"
}

log_eval() {
  local label="$1"
  local log_step="$2"
  local root="$DIAG_ROOT/$label"
  [[ -e "$root/.wandb_logged" ]] && return
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$root/step_6000/metrics.json" \
    --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
    --checkpoint-step 6000 --log-step "$log_step" --metric-prefix "airv32_${label}"
  touch "$root/.wandb_logged"
}

[[ -s "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
validate_metrics "$LEARNED_ROOT" || { echo "missing learned AIRV-32 result" >&2; exit 1; }
if [[ ! -e "$DIAG_ROOT/learned" ]]; then
  ln -s ../learned_airv32 "$DIAG_ROOT/learned"
fi

echo "[airv32-policy] $(date -Is) checkpoint=$CHECKPOINT batch=$EVAL_BATCH"
run_eval random "arch.routed_inference_strategy=random"
log_eval random 6012
for route in 0 1 2 3 4 5; do
  run_eval "fixed_route_$route" "+arch.routed_forced_expert=$route"
  log_eval "fixed_route_$route" "$((6013 + route))"
done

"$PYTHON_BIN" scripts/summarize_cooperative_r2lm.py \
  --root "$DIAG_ROOT" --step 6000 --views 32 --batch-size "$EVAL_BATCH"
touch "$DIAG_ROOT/done"
echo "[airv32-policy] $(date -Is) complete summary=$DIAG_ROOT/summary.json"
