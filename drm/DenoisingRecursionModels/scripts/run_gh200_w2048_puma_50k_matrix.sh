#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_puma_20260810}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SMOKE_MARKER="${DRM_PUMA_SMOKE_MARKER:-$BASE/runs/drm_w512_puma_pretraining_smoke_20260810/PUMA_GPU_SMOKE_COMPLETE}"
PRIORITY_MARKER="${DRM_PRIORITY_MARKER:-$BASE/runs/drm_w2048_conjoint_rl_transfer_factorial_20260810/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE}"
SOURCE_DIR="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_1600000"
SOURCE_CHECKPOINT_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
SOURCE_CONFIG_SHA256=c2d331f8a6cece8a9f5c469b422d4cdb27c86d4c1c99fa4ca6aef4141927e62b
CONTROL_CHECKPOINT="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/matched_control/step_1650000"
CONTROL_COMPLETE="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808/matched_control/PRETRAIN_COMPLETE"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_puma_50k_matrix_20260810}"
QUEUE_RELEASE_MARKER="${DRM_PUMA_QUEUE_RELEASE_MARKER:-$RUN_ROOT/PUMA_QUEUE_RELEASE}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$BASE/checkpoints/drm_w2048_step1600k_puma_50k_matrix_20260810}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
CONFIG=cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_puma
START_STEP=1600000
STOP_STEP=1650000
TRAIN_BATCH=64
PROJECT=arc2026-drm-puma-pretraining

mkdir -p "$RUN_ROOT" "$CHECKPOINT_ROOT" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another PUMA matrix launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$PY" "$SOURCE_CHECKPOINT" "$SOURCE_DIR/all_config.yaml" \
  "$CONTROL_CHECKPOINT" "$NVARC/mixture_manifest.json" \
  "$MEGA/mixture_manifest.json" "$ARCGEN/mixture_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
test -f "$CONTROL_COMPLETE" || {
  echo "matched ordinary 50k control is not complete: $CONTROL_COMPLETE" >&2
  exit 1
}
echo "$SOURCE_CHECKPOINT_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -
echo "$SOURCE_CONFIG_SHA256  $SOURCE_DIR/all_config.yaml" | sha256sum -c -

for marker in "$SMOKE_MARKER" "$PRIORITY_MARKER" "$QUEUE_RELEASE_MARKER"; do
  while ! test -f "$marker"; do
    echo "[$(date -Is)] waiting for prerequisite: $marker"
    sleep 60
  done
done

# The explicit release is required because several pre-existing GH200 waiters
# descend from the factorial marker through different research branches. It is
# created only after a live queue audit proves no earlier arm will race PUMA.

if test ! -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m py_compile pretrain.py models/puma_curriculum.py
  "$PY" -m pytest -q \
    tests/test_puma_curriculum.py \
    tests/test_puma_pretrain_integration.py \
    tests/test_temporal_consistency_pretrain.py \
    tests/test_checkpoint_ttt_eval.py \
    tests/test_puma_50k_launcher.py
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

"$PY" - "$RUN_ROOT/protocol.json" "$SOURCE_CHECKPOINT" \
  "$SOURCE_DIR/all_config.yaml" "$CONTROL_CHECKPOINT" \
  "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
  "$ARCGEN/mixture_manifest.json" <<'PY_PROTOCOL'
import hashlib, json, sys, time
from pathlib import Path

out, source, source_config, control, nvarc, mega, arcgen = map(Path, sys.argv[1:])
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

payload = {
    "protocol": "coverage-preserving progressive-unmasking 50k matrix",
    "source_checkpoint": str(source),
    "source_checkpoint_sha256": sha(source),
    "source_config_sha256": sha(source_config),
    "reused_matched_random_mask_control": str(control),
    "reused_matched_random_mask_control_sha256": sha(control),
    "start_step": 1600000,
    "stop_step": 1650000,
    "global_batch_size": 64,
    "optimizer": "adam_atan2",
    "learning_rate": 3e-5,
    "progressive_reveals_per_active_update": 64,
    "arms": {"puma25": 0.25, "puma50": 0.5, "puma100": 1.0},
    "data_sampling_weights": [0.8, 0.15, 0.05],
    "realized_examples_per_batch": [51, 10, 3],
    "realized_example_fractions": [51 / 64, 10 / 64, 3 / 64],
    "dynamic_online_augmentation": {
        "enabled": True, "dihedral": True, "color": True, "translation": True,
    },
    "mixture_manifest_sha256": {
        str(path): sha(path) for path in (nvarc, mega, arcgen)
    },
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY_PROTOCOL

run_arm() {
  local arm="$1" fraction="$2"
  local checkpoints="$CHECKPOINT_ROOT/$arm"
  local arm_root="$RUN_ROOT/$arm"
  local final="$checkpoints/step_$STOP_STEP"
  mkdir -p "$checkpoints" "$arm_root/wandb" "$RUN_ROOT/torchinductor_cache/$arm"

  if test -s "$final" && test -f "$arm_root/PRETRAIN_COMPLETE"; then
    echo "[$(date -Is)] reusing completed PUMA arm=$arm"
    return
  fi

  local load="$SOURCE_CHECKPOINT" resume_step="$START_STEP" candidate candidate_step
  shopt -s nullglob
  for candidate in "$checkpoints"/step_*; do
    candidate_step="${candidate##*_}"
    if [[ "$candidate_step" =~ ^[0-9]+$ ]] \
      && (( candidate_step > resume_step && candidate_step < STOP_STEP )); then
      load="$candidate"
      resume_step="$candidate_step"
    fi
  done
  shopt -u nullglob

  "$PY" - "$arm_root/run_manifest.json" "$arm" "$fraction" "$load" \
    "$resume_step" <<'PY_MANIFEST'
import json, sys, time
from pathlib import Path
out, arm, fraction, load, resume_step = sys.argv[1:]
Path(out).write_text(json.dumps({
    "arm": arm,
    "progressive_unmasking_fraction": float(fraction),
    "load_checkpoint": load,
    "resume_step": int(resume_step),
    "progressive_unmasking_initialize_from_ordinary_step": 1600000,
    "query_labels_used": False,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}, indent=2, sort_keys=True) + "\n")
PY_MANIFEST

  echo "[$(date -Is)] starting PUMA arm=$arm fraction=$fraction resume_step=$resume_step"
  env WANDB_MODE=online WANDB_PROJECT="$PROJECT" \
    WANDB_RUN_ID="drm-w2048-puma50k-${arm}-20260810" WANDB_RESUME=allow \
    WANDB_RUN_GROUP=drm_w2048_step1600k_puma_50k_matrix_20260810 \
    WANDB_DIR="$arm_root/wandb" \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache/$arm" \
    "$PY" -m torch.distributed.run --nproc-per-node 1 \
      --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
      pretrain.py --config-name "$CONFIG" \
      "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
      "data_sampling_weights=[0.80,0.15,0.05]" \
      +data_sampling_weight_unit=example \
      data_seed_offset="$resume_step" global_batch_size="$TRAIN_BATCH" \
      max_steps="$STOP_STEP" stop_after_steps="$STOP_STEP" \
      load_checkpoint="$load" resume_checkpoint_state=true \
      progressive_unmasking_fraction="$fraction" \
      checkpoint_path="$checkpoints" checkpoint_interval_steps=5000 \
      checkpoint_keep=12 save_optimizer_state=true \
      run_name="drm_w2048_step1600k_${arm}_50k_20260810" \
      project_name="$PROJECT" seed=42

  test -s "$final"
  "$PY" - "$final" "$fraction" <<'PY_AUDIT'
import sys, torch
payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert payload["step"] == 1650000
state = payload["progressive_unmasking_buffer"]
assert state["initialized"] is True
assert state["reveals_per_step"] == 64
assert state["confidence_threshold"] is None
assert state["stage"].numel() == 64
assert bool((state["stage"] > 0).all())
assert 0.0 < float(sys.argv[2]) <= 1.0
print({"step": payload["step"], "stage_range": [int(state["stage"].min()), int(state["stage"].max())]})
PY_AUDIT
  touch "$arm_root/PRETRAIN_COMPLETE"
  echo "[$(date -Is)] completed PUMA arm=$arm"
}

# Run the preregistered coverage-preserving treatment first, then dose response
# and finally the pure progressive mechanism endpoint.
run_arm puma25 0.25
run_arm puma50 0.50
run_arm puma100 1.00

touch "$RUN_ROOT/PUMA_50K_MATRIX_COMPLETE"
echo "[$(date -Is)] PUMA 50k pretraining matrix complete"
