#!/usr/bin/env bash
set -euo pipefail

# Finish the step-3000 gate, isolate EMA router lag with one matched AIRV-8
# evaluation, then resume the exact optimizer state to step 6000.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/../../.venv/bin/python}"
GROUP_ID="${DRM_GROUP_ID:-local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_route_normalized_margin_tournament6k_20260722}"
GROUP_ROOT="$ROOT_DIR/results/$GROUP_ID"
CHECKPOINT_ROOT="$ROOT_DIR/checkpoints/$GROUP_ID"
DIAGNOSTIC_DONE="$GROUP_ROOT/ema_step_3000/policy_diagnostic/done"
RECOVERY="$CHECKPOINT_ROOT/adapted/cooperative/training_state_step_3000.pt"
HYBRID_CHECKPOINT="$CHECKPOINT_ROOT/variants/raw_router_ema_trunk/step_3000"
HYBRID_ROOT="$GROUP_ROOT/ema_step_3000/router_variant_diagnostic/raw_router_ema_trunk_standardized"
HYBRID_METRICS="$HYBRID_ROOT/step_3000/metrics.json"
DATA_PATH="$ROOT_DIR/data/arc1_easy24_aug32_loopdrop4/fold_1"
CONFIG_NAME="cfg_local_arc1_easy_support_w256_cooperative_r2lm_group_capacity_balanced_centered_margin_tournament_eval"

echo "[route-normalized-continuation] $(date -Is) waiting for step-3000 diagnostic"
while [[ ! -e "$DIAGNOSTIC_DONE" ]]; do
  sleep 5
done

if [[ ! -s "$HYBRID_METRICS" ]]; then
  echo "[route-normalized-continuation] $(date -Is) evaluating raw-router/EMA-trunk standardized policy"
  mkdir -p "$HYBRID_ROOT"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT_DIR" \
    "$PYTHON_BIN" "$ROOT_DIR/evaluate_checkpoint.py" \
      --config-name "$CONFIG_NAME" --checkpoint "$HYBRID_CHECKPOINT" \
      --output-dir "$HYBRID_ROOT" global_batch_size=512 \
      "data_paths=[$DATA_PATH]" "data_paths_test=[$DATA_PATH]" \
      arch.routed_inference_strategy=standardized_learned \
      >"$HYBRID_ROOT/worker.log" 2>&1
fi

"$PYTHON_BIN" - "$HYBRID_METRICS" "$HYBRID_CHECKPOINT" <<'PY'
import json, math, sys
from pathlib import Path

metrics_path, checkpoint = map(Path, sys.argv[1:])
payload = json.loads(metrics_path.read_text(encoding="utf-8"))
assert payload["checkpoint"] == str(checkpoint)
for key in ("ARC/pass@1", "ARC/pass@2", "ARC/pass@5", "ARC/pass@10", "ARC/pass@32"):
    assert math.isfinite(float(payload["metrics"][key]))
print(
    "[route-normalized-continuation] hybrid",
    f"pass32={payload['metrics']['ARC/pass@32']:.6f}",
    f"dense={payload['metrics']['all']['accuracy']:.6f}",
    f"seconds={payload['benchmark']['evaluation_seconds']:.1f}",
)
PY

echo "[route-normalized-continuation] $(date -Is) resuming exact step-3000 optimizer state"
exec env \
  DRM_GROUP_ID="$GROUP_ID" \
  DRM_CONFIG_NAME="$CONFIG_NAME" \
  DRM_ROUTED_TRAINING_STRATEGY=group_capacity_learned \
  DRM_TOURNAMENT_INTERVAL=8 \
  DRM_TOURNAMENT_BATCH_SIZE=8 \
  DRM_RESUME_FROM="$RECOVERY" \
  DRM_WANDB_RUN_NAME=cooperative-r2lm-w256-group-capacity-balanced-centered-route-normalized-margin-tournament-arc1easy-6k-cont3000 \
  DRM_WANDB_RUN_ID=coopr2lmgcapbalcentroutenormmarginw256arc1easy6kcont3000 \
  "$ROOT_DIR/scripts/run_local_arc1_easy_w256_cooperative_r2lm_group_capacity_balanced_centered_margin_tournament6k.sh"
