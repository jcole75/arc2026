#!/usr/bin/env bash
set -euo pipefail

# Support-only, zero-update HAPO token-credit feasibility gate. It waits behind
# the existing diagnostic chain and cannot compete with an active local GPU job.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_gcpo_support_credit_20260810/GCPO_SUPPORT_CREDIT_DIAGNOSTIC_COMPLETE}"
DATA="${DRM_SUPPORT_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
CONFIG="${DRM_SOURCE_CONFIG:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/all_config.yaml}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_hapo_token_credit_20260810}"
PROMPT_BATCH="${DRM_PROMPT_BATCH:-8}"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$CHECKPOINT" "$CONFIG" "$DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
mkdir -p "$RUN" "$RUN/provenance" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another HAPO diagnostic launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized local diagnostics: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] local CUDA is active; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
export WANDB_DIR="$EXTERNAL/arc2026-cache/wandb"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR" "$WANDB_DIR"

"$PY" - "$DATA/eval_suite_manifest.json" "$CHECKPOINT" \
  "$RUN/provenance/protocol.json" <<'PY_AUDIT'
import hashlib
import json
import sys
from pathlib import Path

manifest_path, checkpoint, output = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
assert manifest["version"] == "drm-arc2-checkpoint-eval-suite-v1"
assert manifest["num_aug"] == 0
assert manifest["task_groups"]["arc2_holdout30"]["tasks"] == 30
assert manifest["task_groups"]["arc2_holdout30"]["support_pairs"] == 94
digest = hashlib.sha256()
with checkpoint.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
payload = {
    "protocol": "support-only zero-update HAPO token-credit feasibility gate",
    "paper": "https://arxiv.org/abs/2604.11056",
    "support_prompts": 94,
    "query_labels_loaded": False,
    "optimizer_updates": 0,
    "group_size": 4,
    "inference_steps": 16,
    "model_row_forward_calls": 94 * 4 * 16,
    "gradient_boundaries": 4,
    "alpha": 0.2,
    "capacity_bound": 2.0,
    "checkpoint_sha256": digest.hexdigest(),
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_AUDIT

if test ! -f "$RUN/HAPO_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u scripts/diagnose_hapo_token_credit.py \
      --source-config "$CONFIG" \
      --load-checkpoint "$CHECKPOINT" \
      --data-path "$DATA" \
      --output-dir "$RUN" \
      --max-prompts 94 \
      --prompt-batch-size "$PROMPT_BATCH" \
      --group-size 4 \
      --alpha 0.2 \
      --capacity-bound 2.0 \
      --token-temperature 1.0 \
      --position-temperature 1.0 \
      --rollout-inference-steps 16 \
      --gradient-boundaries 4 \
      --seed 820122 \
      --disable-compile
fi

"$PY" - "$RUN/summary.json" <<'PY_VALIDATE'
import json
import sys

summary = json.load(open(sys.argv[1]))
assert summary["status"] == "complete"
assert summary["query_labels_loaded"] is False
assert summary["coefficient_construction_uses_terminal_cell_labels"] is False
assert summary["support_labels_used_only_posthoc"] is True
assert summary["optimizer_updates"] == 0
assert summary["prompt_count"] == 94
assert summary["group_size"] == 4
assert summary["rollout_inference_steps"] == 16
assert summary["gradient_boundaries"] == 4
assert len(summary["retained_boundary_indices"]) == 4
assert len(summary["selected_action_counts_per_boundary"]) == 4
assert summary["selected_actions_per_trajectory"] == sum(
    summary["selected_action_counts_per_boundary"]
)
assert summary["model_row_forward_calls"] == 94 * 4 * 16
assert summary["alpha"] == 0.2
assert summary["capacity_bound"] == 2.0
assert summary["sign_violation_count"] == 0
PY_VALIDATE
echo "[$(date -Is)] HAPO support coefficient gate complete"
