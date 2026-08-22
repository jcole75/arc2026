#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_weight_perturbation_20260813}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
SOURCE_DIR="$BASE/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_1750000"
SOURCE_CHECKPOINT_SHA256=6c56e3b9cc635ca417c7c25f384fbc516199be319a735b16cc7f7ce29b04578e
RUN_ID="${DRM_RUN_ID:-drm_w2048_weight_perturbation_from1750k_to1800k_20260813}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/$RUN_ID}"
CHECKPOINT_ROOT="${DRM_CHECKPOINT_ROOT:-$BASE/checkpoints/$RUN_ID}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
START_STEP=1750000
STOP_STEP="${DRM_STOP_STEP:-1800000}"
PROJECT=arc2026-drm-weight-perturbation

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
echo "$SOURCE_CHECKPOINT_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m py_compile pretrain.py models/recursive_reasoning/rm.py models/losses.py
  "$PY" - <<'PY'
from hydra import compose, initialize_config_dir
from pathlib import Path
with initialize_config_dir(version_base=None, config_dir=str(Path.cwd() / "configs")):
    cfg = compose(config_name="cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6", overrides=["+arch.training_recurrent_weight_noise_schedule_offset_step=0"])
    assert cfg.arch.hidden_size == 2048 and cfg.global_batch_size == 64
    assert cfg.lr == 6e-6 and cfg.lr_min_ratio == 1.0
    assert hasattr(cfg.arch, "training_recurrent_weight_noise_schedule_offset_step")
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

"$PY" - "$RUN_ROOT/run_manifest.json" "$load_checkpoint" "$resume_step" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out, resume, resume_step = sys.argv[1:]
source = Path("/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_standard_continuation_1650k_to2m_20260812/step_1750000")
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
x = {
    "protocol": "matched 50k W2048 continuation with train-only coherent recurrent weight perturbation",
    "source_checkpoint": str(source), "source_checkpoint_sha256": sha(source),
    "resume_checkpoint": resume, "resume_step": int(resume_step),
    "start_step": 1750000, "stop_step": 1800000,
    "global_batch_size": 64, "optimizer": "adam_atan2",
    "lr": 6e-6, "lr_schedule": "constant terminal LR", "seed": 42,
    "data_sampling_weights": [0.8, 0.15, 0.05],
    "data_sampling_weight_unit": "example",
    "realized_examples_per_batch": [51, 10, 3],
    "dynamic_online_augmentation": True,
    "checkpoint_interval_steps": 25000,
    "treatment_only_difference": "train-only recurrent matrix weight noise",
    "weight_noise_relative_rms": 0.001,
    "weight_noise_seed": 1729,
    "weight_noise_schedule_local_steps": {"offset": 1750000, "warmup": 1250, "anneal_start": 37500, "anneal_end": 50000},
    "evaluation_weights": "clean; perturbation is nonpersistent and reaches zero at terminal step",
    "code_sha256": {p: sha(Path(p)) for p in ("models/recursive_reasoning/rm.py", "pretrain.py", "models/layers.py", "scripts/run_gh200_w2048_weight_perturbation_50k.sh")},
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
Path(out).write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")
PY

env WANDB_MODE=online WANDB_PROJECT="$PROJECT" \
  WANDB_RUN_ID="$RUN_ID" WANDB_RESUME=allow WANDB_RUN_GROUP="$RUN_ID" \
  WANDB_DIR="$RUN_ROOT/wandb" \
  TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
  "$PY" -m torch.distributed.run --nproc-per-node 1 \
    --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py --config-name cfg_pretrain_support_idfree_w2048_c4_continuation_lr6e6 \
    +arch.training_recurrent_weight_noise_relative_std=0.001 \
    +arch.training_recurrent_weight_noise_seed=1729 \
    +arch.training_recurrent_weight_noise_schedule_offset_step=1750000 \
    +arch.training_recurrent_weight_noise_warmup_steps=1250 \
    +arch.training_recurrent_weight_noise_anneal_start_step=37500 \
    +arch.training_recurrent_weight_noise_anneal_end_step=50000 \
    "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
    "data_sampling_weights=[0.80,0.15,0.05]" \
    +data_sampling_weight_unit=example data_seed_offset="$resume_step" \
    global_batch_size=64 max_steps="$STOP_STEP" stop_after_steps="$STOP_STEP" \
    load_checkpoint="$load_checkpoint" resume_checkpoint_state=true \
    checkpoint_path="$CHECKPOINT_ROOT" checkpoint_interval_steps=25000 \
    checkpoint_keep=15 save_optimizer_state=true \
    run_name="$RUN_ID" project_name="$PROJECT" seed=42

test -s "$CHECKPOINT_ROOT/step_$STOP_STEP"
sha256sum "$CHECKPOINT_ROOT/step_$STOP_STEP" > "$CHECKPOINT_ROOT/step_$STOP_STEP.sha256"
"$PY" - "$CHECKPOINT_ROOT/step_$STOP_STEP" "$RUN_ROOT/terminal_report.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
checkpoint, output = map(Path, sys.argv[1:])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
assert int(payload["step"]) == 1_800_000
assert len(payload.get("optimizer_state_dicts", [])) == 1
report = {
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    "step": int(payload["step"]),
    "optimizer_state_count": len(payload["optimizer_state_dicts"]),
    "terminal_weight_noise_scale": 0.0,
    "clean_evaluation_required": True,
}
output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
PY
touch "$RUN_ROOT/PRETRAIN_COMPLETE"
