#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SOURCE_DIR="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/input_denoising_lite"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_1650000"
SOURCE_CHECKPOINT_SHA256=d570137509681c32a8b3a61088903585c47f36cd3cf2745c9d23f25a4e723780
SOURCE_CONFIG_SHA256=18c46bade60f80f9f7c62209f57d4f709431076ae5a2d038af49eeea6ed7f169
RUN_ID="${DRM_RUN_ID:-drm_w2048_conjoint_continuation_1650k_to1700k_20260812}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/$RUN_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$BASE/checkpoints/$RUN_ID}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
START_STEP=1650000
STOP_STEP=1700000
PROJECT=arc2026-drm-pretrain
WANDB_GROUP="${DRM_WANDB_GROUP:-drm_w2048_standard_continuation_1650k_to2m_20260812}"

mkdir -p "$RUN_ROOT/wandb" "$CHECKPOINT_ROOT" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE_CHECKPOINT" "$SOURCE_DIR/all_config.yaml" \
  "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
  "$ARCGEN/mixture_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
echo "$SOURCE_CHECKPOINT_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -
echo "$SOURCE_CONFIG_SHA256  $SOURCE_DIR/all_config.yaml" | sha256sum -c -

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_input_denoising_adapter.py tests/test_support_context.py
  "$PY" -m py_compile pretrain.py models/input_denoising_adapter.py \
    models/recursive_reasoning/rm.py models/losses.py
  "$PY" - <<'PY'
from hydra import compose, initialize_config_dir
from pathlib import Path
with initialize_config_dir(version_base=None, config_dir=str(Path.cwd() / "configs")):
    cfg = compose(config_name="cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6_input_denoising_lite")
    assert cfg.arch.hidden_size == 2048 and cfg.arch.input_denoising
    assert cfg.global_batch_size == 64
    assert cfg.lr == 6e-6 and cfg.lr_min_ratio == 1.0 and cfg.lr_warmup_steps == 0
    assert cfg.max_steps == 1700000 and not cfg.resume_optimizer_allow_appended_params
PY
  "$PY" - "$SOURCE_CHECKPOINT" <<'PY'
import sys, torch
x = torch.load(sys.argv[1], map_location="cpu", mmap=True, weights_only=False)
assert x["step"] == 1650000 and x["optimizer_state_dicts"]
keys = x["model_state_dict"]
assert any("input_denoiser" in key for key in keys)
print("source optimizer and input-denoiser audit passed")
PY
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

load_checkpoint="$SOURCE_CHECKPOINT"
resume_step=$START_STEP
shopt -s nullglob
for candidate in "$CHECKPOINT_ROOT"/step_*; do
  candidate_step="${candidate##*_}"
  if [[ "$candidate_step" =~ ^[0-9]+$ ]] \
    && (( candidate_step >= START_STEP && candidate_step <= STOP_STEP )) \
    && (( candidate_step > resume_step )); then
    load_checkpoint="$candidate"
    resume_step="$candidate_step"
  fi
done
shopt -u nullglob
if (( resume_step == STOP_STEP )); then
  touch "$RUN_ROOT/PRETRAIN_COMPLETE"
  exit 0
fi

"$PY" - "$RUN_ROOT/run_manifest.json" "$load_checkpoint" "$resume_step" \
  "$SOURCE_CHECKPOINT" "$SOURCE_DIR/all_config.yaml" \
  "$ROOT/configs/cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6_input_denoising_lite.yaml" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out, resume, resume_step, source, source_config, experiment_config = sys.argv[1:]
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
x = {
    "protocol": "W2048 conjoint dose extension from step 1.65M to 1.70M",
    "source_checkpoint": source, "source_checkpoint_sha256": sha(source),
    "source_config": source_config, "source_config_sha256": sha(source_config),
    "experiment_config_sha256": sha(experiment_config),
    "resume_checkpoint": resume, "resume_step": int(resume_step),
    "start_step": 1650000, "stop_step": 1700000,
    "global_batch_size": 64, "optimizer": "adam_atan2",
    "lr": 6e-6, "lr_schedule": "constant terminal LR", "seed": 42,
    "input_denoising": {"enabled": True, "aux_weight": 0.03,
        "feedback": False, "clean_probability": 0.5,
        "mask_rates": [0.10, 0.25]},
    "data_sampling_weights": [0.8, 0.15, 0.05],
    "data_sampling_weight_unit": "example",
    "realized_examples_per_batch": [51, 10, 3],
    "realized_example_fractions": [51/64, 10/64, 3/64],
    "dynamic_online_augmentation": True,
    "checkpoint_interval_steps": 25000,
    "wandb_project": "arc2026-drm-pretrain",
    "wandb_group": "drm_w2048_standard_continuation_1650k_to2m_20260812",
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
Path(out).write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")
PY

env WANDB_MODE=online WANDB_PROJECT="$PROJECT" \
  WANDB_RUN_ID="$RUN_ID" WANDB_RESUME=allow WANDB_RUN_GROUP="$WANDB_GROUP" \
  WANDB_DIR="$RUN_ROOT/wandb" \
  TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
  "$PY" -m torch.distributed.run --nproc-per-node 1 \
    --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py --config-name \
      cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6_input_denoising_lite \
    "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
    "data_sampling_weights=[0.80,0.15,0.05]" \
    +data_sampling_weight_unit=example data_seed_offset="$resume_step" \
    global_batch_size=64 max_steps="$STOP_STEP" stop_after_steps="$STOP_STEP" \
    load_checkpoint="$load_checkpoint" resume_checkpoint_state=true \
    resume_optimizer_allow_appended_params=false \
    checkpoint_path="$CHECKPOINT_ROOT" checkpoint_interval_steps=25000 \
    checkpoint_keep=3 save_optimizer_state=true run_name="$RUN_ID" \
    project_name="$PROJECT" seed=42

test -s "$CHECKPOINT_ROOT/step_$STOP_STEP"
touch "$RUN_ROOT/PRETRAIN_COMPLETE"
