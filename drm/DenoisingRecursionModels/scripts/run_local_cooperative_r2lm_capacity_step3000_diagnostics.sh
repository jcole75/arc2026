#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_capacity_tournament_only6k_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/$GROUP_ID/adapted/cooperative/step_3000}"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_w256_cooperative_r2lm_capacity_tournament_only_eval}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-512}"
STEP="${DRM_CHECKPOINT_STEP:-3000}"
VIEWS="${DRM_VIEWS_PER_TASK:-8}"
DIAG_ROOT="$GROUP_ROOT/ema_step_$STEP/policy_diagnostic"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-cooperative-r2lm-w256-capacity-tournament-only-arc1easy-6k}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-coopr2lmcapto4w256arc1easy6k20260721}"
LOG_STEP_BASE="${DRM_WANDB_LOG_STEP_BASE:-7000}"

mkdir -p "$DIAG_ROOT/.locks"
exec 9>"$DIAG_ROOT/.locks/worker.lock"
if ! flock -n 9; then
  echo "[capacity-diagnostic] another worker owns $DIAG_ROOT" >&2
  exit 1
fi
exec > >(tee -a "$DIAG_ROOT/worker.log") 2>&1
cd "$ROOT_DIR"

validate_metrics() {
  local root="$1" metrics diagnostics
  metrics="$root/step_$STEP/metrics.json"
  diagnostics="$root/step_$STEP/evaluators/ARC/candidate_diagnostics.json"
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
    echo "[capacity-diagnostic] policy=$label already complete"
    return
  fi
  echo "[capacity-diagnostic] $(date -Is) starting policy=$label"
  mkdir -p "$output"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$output" "global_batch_size=$EVAL_BATCH" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" "$@"
  validate_metrics "$output"
}

log_eval() {
  local label="$1"
  local log_step="$2"
  local root="$DIAG_ROOT/$label"
  [[ -e "$root/.wandb_logged" ]] && return
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$root/step_$STEP/metrics.json" \
    --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" --run-name "$WANDB_RUN_NAME" \
    --checkpoint-step "$STEP" --log-step "$log_step" --metric-prefix "step${STEP}_${label}"
  touch "$root/.wandb_logged"
}

[[ -s "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }
echo "[capacity-diagnostic] $(date -Is) checkpoint=$CHECKPOINT batch=$EVAL_BATCH"
run_eval learned
run_eval capacity "arch.routed_inference_strategy=capacity_learned"
run_eval centered "arch.routed_inference_strategy=centered_learned"
run_eval standardized "arch.routed_inference_strategy=standardized_learned"
run_eval group_learned "arch.routed_inference_strategy=group_learned"
run_eval group_capacity "arch.routed_inference_strategy=group_capacity_learned"
run_eval group_centered "arch.routed_inference_strategy=group_centered_learned"
run_eval group_standardized "arch.routed_inference_strategy=group_standardized_learned"
run_eval supervised_window_standardized "arch.routed_inference_strategy=supervised_window_standardized"
run_eval supervised_window_sticky "arch.routed_inference_strategy=supervised_window_sticky_standardized"
run_eval supervised_window_group_warmup "arch.routed_inference_strategy=supervised_window_group_warmup_standardized"
run_eval supervised_window_soft "arch.routed_inference_strategy=supervised_window_soft_standardized"
run_eval fixed_ensemble "arch.routed_inference_strategy=balanced_fixed"
run_eval random "arch.routed_inference_strategy=random"
for route in 0 1 2 3 4 5; do
  run_eval "fixed_route_$route" "+arch.routed_forced_expert=$route"
done

log_eval learned "$((LOG_STEP_BASE + 1))"
log_eval capacity "$((LOG_STEP_BASE + 2))"
log_eval centered "$((LOG_STEP_BASE + 3))"
log_eval standardized "$((LOG_STEP_BASE + 4))"
log_eval group_learned "$((LOG_STEP_BASE + 5))"
log_eval group_capacity "$((LOG_STEP_BASE + 6))"
log_eval group_centered "$((LOG_STEP_BASE + 7))"
log_eval group_standardized "$((LOG_STEP_BASE + 8))"
log_eval supervised_window_standardized "$((LOG_STEP_BASE + 9))"
log_eval supervised_window_sticky "$((LOG_STEP_BASE + 10))"
log_eval supervised_window_group_warmup "$((LOG_STEP_BASE + 11))"
log_eval supervised_window_soft "$((LOG_STEP_BASE + 12))"
log_eval fixed_ensemble "$((LOG_STEP_BASE + 13))"
log_eval random "$((LOG_STEP_BASE + 14))"
for route in 0 1 2 3 4 5; do
  log_eval "fixed_route_$route" "$((LOG_STEP_BASE + 15 + route))"
done

"$PYTHON_BIN" scripts/summarize_cooperative_r2lm.py \
  --root "$DIAG_ROOT" --step "$STEP" --views "$VIEWS" --batch-size "$EVAL_BATCH"
touch "$DIAG_ROOT/done"
echo "[capacity-diagnostic] $(date -Is) complete summary=$DIAG_ROOT/summary.json"
