#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${DRM_ROOT_DIR:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PYTHON_BIN="${DRM_PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_r2lm_full_forced_experts_airv32_20260721}"
GROUP_ROOT="${DRM_GROUP_ROOT:-$ROOT_DIR/results/$GROUP_ID}"
CHECKPOINT="${DRM_CHECKPOINT:-$ROOT_DIR/checkpoints/local_arc1_easy_r2lm_full_ttt24k_airv32_20260720/adapted/r2lm_full/step_24000}"
LEARNED_ROOT="${DRM_LEARNED_ROOT:-$ROOT_DIR/results/local_arc1_easy_r2lm_full_ttt24k_airv32_20260720/ema_step_24000/step_24000}"
ALIGNED_LEARNED_DIR="$GROUP_ROOT/learned_router_rng_aligned"
DATA_PATH="${DRM_DATA_PATH:-$ROOT_DIR/data/arc1_easy24_aug32}"
CONFIG_NAME="${DRM_CONFIG_NAME:-cfg_local_arc1_easy_support_r2lm_full_eval}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE:-256}"
WANDB_PROJECT="${DRM_WANDB_PROJECT:-arc2026-drm-local-architecture}"
WANDB_RUN_NAME="${DRM_WANDB_RUN_NAME:-r2lm-full-w512-c4-tiedtokens-arc1easy-ttt24k-airv32}"
WANDB_RUN_ID="${DRM_WANDB_RUN_ID:-r2lmfullarc1easy24k20260720}"
LOG_PATH="$GROUP_ROOT/worker.log"
LOCK_PATH="${DRM_LOCK_PATH:-/tmp/$GROUP_ID.lock}"

mkdir -p "$GROUP_ROOT"
exec 9>"$LOCK_PATH"
if ! flock -n 9; then
  echo "[forced-expert] another worker holds $LOCK_PATH" >&2
  exit 1
fi
exec > >(tee -a "$LOG_PATH") 2>&1
cd "$ROOT_DIR"

validate_metrics() {
  local expert="$1"
  local metrics="$GROUP_ROOT/expert_${expert}/step_24000/metrics.json"
  local diagnostics="$GROUP_ROOT/expert_${expert}/step_24000/evaluators/ARC/candidate_diagnostics.json"
  [[ -s "$metrics" && -s "$diagnostics" ]] || return 1
  "$PYTHON_BIN" - "$metrics" "$diagnostics" <<'PY'
import json
import math
import sys

metrics = json.load(open(sys.argv[1], encoding="utf-8"))["metrics"]
diagnostics = json.load(open(sys.argv[2], encoding="utf-8"))
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(metrics[key]))
assert math.isfinite(float(metrics["all"]["accuracy"]))
assert len(diagnostics["queries"]) == 24
PY
}

[[ -s "$CHECKPOINT" ]] || { echo "[forced-expert] missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -d "$DATA_PATH" ]] || { echo "[forced-expert] missing dataset: $DATA_PATH" >&2; exit 1; }
[[ -s "$LEARNED_ROOT/metrics.json" ]] || { echo "[forced-expert] missing learned metrics" >&2; exit 1; }
[[ -s "$LEARNED_ROOT/evaluators/ARC/candidate_diagnostics.json" ]] || {
  echo "[forced-expert] missing learned diagnostics" >&2
  exit 1
}

echo "[forced-expert] $(date -Is) group=$GROUP_ID checkpoint=$CHECKPOINT batch=$EVAL_BATCH_SIZE"
for expert in 0 1 2 3 4 5 6; do
  output_dir="$GROUP_ROOT/expert_${expert}"
  metrics="$output_dir/step_24000/metrics.json"
  if validate_metrics "$expert"; then
    echo "[forced-expert] expert=$expert already complete"
  else
    echo "[forced-expert] $(date -Is) starting expert=$expert"
    mkdir -p "$output_dir"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
      "$PYTHON_BIN" evaluate_checkpoint.py \
        --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
        --output-dir "$output_dir" "global_batch_size=$EVAL_BATCH_SIZE" \
        "+arch.routed_forced_expert=$expert" \
        "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
    validate_metrics "$expert"
    echo "[forced-expert] $(date -Is) finished expert=$expert"
  fi
  if [[ ! -e "$output_dir/.wandb_logged" ]]; then
    "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
      --metrics "$metrics" --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" \
      --run-name "$WANDB_RUN_NAME" --checkpoint-step 24000 \
      --log-step "$((24003 + expert))" --metric-prefix "forced_expert_${expert}"
    touch "$output_dir/.wandb_logged"
  fi
done

aligned_metrics="$ALIGNED_LEARNED_DIR/step_24000/metrics.json"
aligned_diagnostics="$ALIGNED_LEARNED_DIR/step_24000/evaluators/ARC/candidate_diagnostics.json"
if [[ ! -s "$aligned_metrics" || ! -s "$aligned_diagnostics" ]]; then
  echo "[forced-expert] $(date -Is) starting RNG-aligned learned router"
  mkdir -p "$ALIGNED_LEARNED_DIR"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" evaluate_checkpoint.py \
      --config-name "$CONFIG_NAME" --checkpoint "$CHECKPOINT" \
      --output-dir "$ALIGNED_LEARNED_DIR" "global_batch_size=$EVAL_BATCH_SIZE" \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]"
fi
if [[ ! -e "$ALIGNED_LEARNED_DIR/.wandb_logged" ]]; then
  "$PYTHON_BIN" scripts/log_airv_metrics_wandb.py \
    --metrics "$aligned_metrics" --project "$WANDB_PROJECT" --run-id "$WANDB_RUN_ID" \
    --run-name "$WANDB_RUN_NAME" --checkpoint-step 24000 \
    --log-step 24010 --metric-prefix "learned_router_rng_aligned"
  touch "$ALIGNED_LEARNED_DIR/.wandb_logged"
fi

"$PYTHON_BIN" scripts/summarize_r2lm_forced_experts.py \
  --root "$GROUP_ROOT" \
  --learned-metrics "$aligned_metrics" \
  --learned-diagnostics "$aligned_diagnostics" \
  --historical-learned-metrics "$LEARNED_ROOT/metrics.json"
touch "$GROUP_ROOT/done"
echo "[forced-expert] $(date -Is) complete summary=$GROUP_ROOT/summary.json"
