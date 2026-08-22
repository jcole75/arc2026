#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$EXTERNAL/arc2026-runs/drm_w2048_draft_refine_screen_20260809/DRAFT_REFINE_SCREEN_COMPLETE}"
DATA="${DRM_SMOKE_DATA:-$ROOT/data/arc1_easy24_aug32}"
RUN="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w512_puma_pretraining_smoke_20260810}"
CHECKPOINTS="$RUN/checkpoints"
CONFIG=cfg_pretrain_support_idfree_w512_c4_puma_smoke

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL" || {
  echo "external artifact volume is not mounted at $EXTERNAL" >&2
  exit 1
}
for path in "$PY" "$DATA/train/dataset.json" "$DATA/test/dataset.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

mkdir -p "$RUN" "$CHECKPOINTS" "$RUN/wandb" "$RUN/torchinductor_cache"
exec 9>"$RUN/launcher.lock"
flock -n 9 || { echo "another PUMA smoke owns the lock"; exit 0; }
exec > >(tee -a "$RUN/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized local experiments: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] another local CUDA process is active; waiting"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$EXTERNAL/arc2026-cache/huggingface"
export TORCH_HOME="$EXTERNAL/arc2026-cache/torch"
export WANDB_DIR="$RUN/wandb"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export TMPDIR="$EXTERNAL/arc2026-cache/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TMPDIR"

if test ! -f "$RUN/PREFLIGHT_COMPLETE"; then
  "$PY" -m py_compile pretrain.py models/puma_curriculum.py
  "$PY" -m pytest -q \
    tests/test_puma_curriculum.py \
    tests/test_puma_pretrain_integration.py \
    tests/test_temporal_consistency_pretrain.py \
    tests/test_checkpoint_ttt_eval.py
  touch "$RUN/PREFLIGHT_COMPLETE"
fi

run_to_step() {
  local stop="$1" load="$2"
  local args=(
    -m torch.distributed.run --nproc-per-node 1 --rdzv_backend=c10d
    --rdzv_endpoint=localhost:0 --nnodes=1 pretrain.py
    --config-name "$CONFIG"
    "data_paths=[$DATA]"
    "data_paths_test=[]"
    global_batch_size=4
    epochs=100
    max_steps=8
    stop_after_steps="$stop"
    checkpoint_path="$CHECKPOINTS"
    checkpoint_interval_steps=4
    checkpoint_keep=2
    save_optimizer_state=true
    run_name=drm_w512_puma_pretraining_smoke_20260810
    project_name=arc2026-drm-puma-smoke
    seed=8200810
  )
  if test -n "$load"; then
    args+=(load_checkpoint="$load" resume_checkpoint_state=true)
  fi
  env WANDB_MODE=disabled DISABLE_COMPILE=1 "$PY" "${args[@]}"
}

if test ! -s "$CHECKPOINTS/step_4"; then
  run_to_step 4 ""
fi
test -s "$CHECKPOINTS/step_4"

"$PY" - "$CHECKPOINTS/step_4" 4 1 <<'PY_AUDIT'
import sys
import torch

path, expected_step, expected_stage = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
payload = torch.load(path, map_location="cpu", weights_only=False)
assert payload["step"] == expected_step
state = payload["progressive_unmasking_buffer"]
assert state["initialized"] is True
assert state["stage"].tolist() == [expected_stage] * 4
assert state["masked"].sum(dim=1).max().item() < 900
assert state["masked"].sum(dim=1).min().item() > 0
assert len(payload["optimizer_state_dicts"]) > 0
print({"step": expected_step, "stage": state["stage"].tolist()})
PY_AUDIT

if test ! -s "$CHECKPOINTS/step_8"; then
  run_to_step 8 "$CHECKPOINTS/step_4"
fi
test -s "$CHECKPOINTS/step_8"

"$PY" - "$CHECKPOINTS/step_4" "$CHECKPOINTS/step_8" <<'PY_RESUME_AUDIT'
import sys
import torch

first = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
second = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
a = first["progressive_unmasking_buffer"]
b = second["progressive_unmasking_buffer"]
assert second["step"] == 8
assert b["stage"].tolist() == [2, 2, 2, 2]
assert a["batch"].keys() == b["batch"].keys()
for key in a["batch"]:
    assert torch.equal(a["batch"][key], b["batch"][key]), key
assert bool((b["masked"].sum(dim=1) < a["masked"].sum(dim=1)).all())
changed = any(
    not torch.equal(first["model_state_dict"][key], second["model_state_dict"][key])
    for key in first["model_state_dict"]
)
assert changed
print({
    "step": second["step"],
    "stage": b["stage"].tolist(),
    "remaining_masks": b["masked"].sum(dim=1).tolist(),
    "model_parameters_changed_after_resume": changed,
})
PY_RESUME_AUDIT

touch "$RUN/PUMA_GPU_SMOKE_COMPLETE"
echo "[$(date -Is)] PUMA optimizer/checkpoint/resume smoke complete"
