#!/usr/bin/env bash
set -euo pipefail

# Support-only, zero-update path-conditioned hindsight diagnostic.  It is
# serialized behind HAPO and never competes with an active local CUDA process.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_hapo_token_credit_20260810/HAPO_TOKEN_CREDIT_DIAGNOSTIC_COMPLETE}"
DATA="${DRM_SUPPORT_DATA:-$EXTERNAL/arc2026-data/drm/arc2_holdout30_aug0_seed626262}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt}"
CONFIG="${DRM_SOURCE_CONFIG:-$EXTERNAL/arc2026-runs/drm_w2048_step1600k_dynamic_eval_20260808/checkpoints/all_config.yaml}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w2048_peer_scratchpad_hsd_20260810}"
PROMPT_BATCH="${DRM_PROMPT_BATCH:-4}"

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$CHECKPOINT" "$CONFIG" "$DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
mkdir -p "$RUN" "$RUN/provenance" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another peer-scratchpad diagnostic owns the lock"; exit 0; }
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
    "protocol": "support-only zero-update successful-peer scratchpad HSD gate",
    "paper": "https://arxiv.org/abs/2606.15576",
    "paper_faithful_training_objective": False,
    "scope": "scratchpad-only carrier test; paper also conditions on the ground-truth answer",
    "canonical_support_prompts": 94,
    "query_labels_loaded": False,
    "optimizer_updates": 0,
    "augmentation_views": 2,
    "augmentation_mode": "dynamic online complete D4/color/translation",
    "group_size": 4,
    "inference_steps": 16,
    "rollout_model_row_forward_calls": 94 * 2 * 4 * 16,
    "gradient_boundaries": 1,
    "peer_condition": "failed visible state plus successful same-boundary scratchpad",
    "peer_selection": "seeded uniform successful sibling per failed rollout",
    "random_control": "failed visible state plus different failed same-boundary scratchpad",
    "endpoint_control": "successful final grid forward-masked at the same boundary",
    "checkpoint_sha256": digest.hexdigest(),
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, indent=2, sort_keys=True))
PY_AUDIT

if test ! -f "$RUN/PEER_SCRATCHPAD_HSD_DIAGNOSTIC_COMPLETE"; then
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u scripts/diagnose_peer_scratchpad_hsd.py \
      --source-config "$CONFIG" \
      --load-checkpoint "$CHECKPOINT" \
      --data-path "$DATA" \
      --output-dir "$RUN" \
      --max-prompts 94 \
      --prompt-batch-size "$PROMPT_BATCH" \
      --augmentation-views 2 \
      --group-size 4 \
      --token-temperature 1.0 \
      --position-temperature 1.0 \
      --rollout-inference-steps 16 \
      --seed 820123 \
      --disable-compile
fi

"$PY" - "$RUN/summary.json" <<'PY_VALIDATE'
import json
import sys

summary = json.load(open(sys.argv[1]))
assert summary["status"] == "complete"
assert summary["paper_faithful_training_objective"] is False
assert summary["query_labels_loaded"] is False
assert summary["optimizer_updates"] == 0
assert summary["canonical_support_prompt_count"] == 94
assert summary["prompt_view_count"] == 188
assert summary["augmentation_views"] == 2
assert summary["group_size"] == 4
assert summary["rollout_inference_steps"] == 16
assert summary["gradient_boundaries"] == 1
assert summary["rollout_model_row_forward_calls"] == 94 * 2 * 4 * 16
assert summary["successful_peer_state_contains_target_grid"] is False
assert summary["peer_selection"] == "seeded uniform successful sibling per failed rollout"
assert summary["support_labels_used_to_select_successful_peer"] is True
assert summary["support_labels_used_only_for_selection_and_posthoc_scoring"] is True
assert summary["model_row_forward_calls"] >= summary["rollout_model_row_forward_calls"]
PY_VALIDATE
echo "[$(date -Is)] peer-scratchpad HSD diagnostic complete"
