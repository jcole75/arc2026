#!/usr/bin/env bash
set -euo pipefail

# Keep the ordinary W2048 pretraining lineage running until an operator stops
# this supervisor.  Each trainer invocation has a finite, resumable horizon so
# failures remain inspectable, but the supervisor itself has no terminal step.

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
RUN_ID="${DRM_RUN_ID:-drm_w2048_standard_continuation_1650k_to2m_20260812}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/$RUN_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$BASE/checkpoints/$RUN_ID}"
SOURCE_CHECKPOINT="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/matched_control/step_1650000"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
PROJECT=arc2026-drm-pretrain
START_STEP=1650000
CHUNK_STEPS="${DRM_CHUNK_STEPS:-250000}"
CURRENT_SESSION="${DRM_CURRENT_SESSION:-drm_w2048_standard_1650k_to2m_20260812}"

if ! [[ "$CHUNK_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "DRM_CHUNK_STEPS must be a positive integer, got: $CHUNK_STEPS" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/wandb" "$CHECKPOINT_ROOT" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE_CHECKPOINT" \
  "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
  "$ARCGEN/mixture_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

# The old finite invocation owns this GPU until its clean checkpoint handoff.
# Waiting for its tmux session avoids concurrent writers to the optimizer and
# W&B lineage.  Set DRM_CURRENT_SESSION='' when starting from an idle host.
if [[ -n "$CURRENT_SESSION" ]]; then
  while tmux has-session -t "$CURRENT_SESSION" 2>/dev/null; do
    sleep 60
  done
fi

# Preserve the historical marker as a milestone, but make it unambiguous that
# reaching 2.0M is no longer completion of the ordinary mainline.
if [[ -f "$RUN_ROOT/PRETRAIN_COMPLETE" ]]; then
  mv "$RUN_ROOT/PRETRAIN_COMPLETE" "$RUN_ROOT/LEGACY_2M_MILESTONE_COMPLETE"
fi
touch "$RUN_ROOT/INDEFINITE_SUPERVISOR_ACTIVE"
trap 'rm -f "$RUN_ROOT/INDEFINITE_SUPERVISOR_ACTIVE"' EXIT

latest_checkpoint() {
  local best="$SOURCE_CHECKPOINT"
  local best_step=$START_STEP
  local candidate candidate_step
  shopt -s nullglob
  for candidate in "$CHECKPOINT_ROOT"/step_*; do
    candidate_step="${candidate##*_}"
    if [[ "$candidate_step" =~ ^[0-9]+$ ]] \
      && (( candidate_step > best_step )) \
      && [[ -s "$candidate" ]]; then
      best="$candidate"
      best_step="$candidate_step"
    fi
  done
  shopt -u nullglob
  printf '%s\n' "$best"
}

while true; do
  load_checkpoint="$(latest_checkpoint)"
  resume_step="${load_checkpoint##*_}"
  target_step=$((resume_step + CHUNK_STEPS))
  echo "[indefinite] resume=$resume_step target=$target_step checkpoint=$load_checkpoint"

  "$PY" - "$RUN_ROOT/indefinite_manifest.json" "$load_checkpoint" \
    "$resume_step" "$target_step" "$CHUNK_STEPS" <<'PY'
import json, sys, time
from pathlib import Path

out, checkpoint, resume_step, target_step, chunk_steps = sys.argv[1:]
payload = {
    "protocol": "indefinite ordinary W2048 continuation in resumable chunks",
    "terminal_step": None,
    "resume_checkpoint": checkpoint,
    "resume_step": int(resume_step),
    "current_chunk_target_step": int(target_step),
    "chunk_steps": int(chunk_steps),
    "global_batch_size": 64,
    "optimizer": "adam_atan2",
    "optimizer_state_resumed": True,
    "lr": 6e-6,
    "lr_schedule": "constant",
    "warmup_steps": 0,
    "data_sampling_weights": [0.8, 0.15, 0.05],
    "data_sampling_weight_unit": "example",
    "realized_examples_per_batch": [51, 10, 3],
    "dynamic_online_augmentation": True,
    "checkpoint_interval_steps": 25000,
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
path = Path(out)
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(path)
PY

  env WANDB_MODE=online WANDB_PROJECT="$PROJECT" \
    WANDB_RUN_ID="$RUN_ID" WANDB_RESUME=allow WANDB_RUN_GROUP="$RUN_ID" \
    WANDB_DIR="$RUN_ROOT/wandb" \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -m torch.distributed.run --nproc-per-node 1 \
      --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
      pretrain.py --config-name cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6 \
      "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
      "data_sampling_weights=[0.80,0.15,0.05]" \
      +data_sampling_weight_unit=example data_seed_offset="$resume_step" \
      epochs=1000000 eval_interval=1 min_eval_interval=1000000 \
      global_batch_size=64 max_steps="$target_step" stop_after_steps="$target_step" \
      load_checkpoint="$load_checkpoint" resume_checkpoint_state=true \
      checkpoint_path="$CHECKPOINT_ROOT" checkpoint_interval_steps=25000 \
      checkpoint_keep=15 save_optimizer_state=true \
      run_name="$RUN_ID" project_name="$PROJECT" seed=42

  target_checkpoint="$CHECKPOINT_ROOT/step_$target_step"
  test -s "$target_checkpoint"
  target_sha256="$(sha256sum "$target_checkpoint" | awk '{print $1}')"
  "$PY" - "$RUN_ROOT/indefinite_milestones.jsonl" "$target_checkpoint" \
    "$target_step" "$target_sha256" <<'PY'
import json, sys, time
from pathlib import Path

out, checkpoint, step, sha256 = sys.argv[1:]
row = {
    "checkpoint": checkpoint,
    "step": int(step),
    "sha256": sha256,
    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
with Path(out).open("a") as handle:
    handle.write(json.dumps(row, sort_keys=True) + "\n")
PY
done
