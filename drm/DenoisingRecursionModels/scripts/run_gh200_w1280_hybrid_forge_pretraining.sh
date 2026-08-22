#!/usr/bin/env bash
set -Eeuo pipefail

# Long optimizer-preserving continuation selected by the preceding Forge-query
# hyperparameter sweep. This mirrors the live base-W1280 second pass rather
# than the abandoned W2048 continuation recipe.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_codet5_support_edit_20260816}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SWEEP="${DRM_SWEEP_RUN:-$BASE/runs/drm_w1280_hybrid_forge_pretrain_sweep_20260816}"
RESEARCH_GATE="${DRM_RESEARCH_GATE:-$SWEEP/HYBRID_RESEARCH_COMPLETE}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
FORGE="$BASE/data/drm_pool_concept_forge_train_safe_seed20260815"
MODEL="${DRM_CODET5_LARGE_MODEL_PATH:-$BASE/models/codet5_large_20260815}"
ENCODER_MICROBATCH="${DRM_SUPPORT_ENCODER_MICROBATCH:-16}"
START_STEP=1600000

while [[ ! -s "$SWEEP/COMPLETE" ]]; do
  [[ ! -s "$SWEEP/FAILED" ]] || {
    echo "sweep failed: $SWEEP" >&2
    exit 1
  }
  sleep 30
done

# Selection is not the end of the research phase: the separate data-mixture
# comparison must be incorporated before authorizing the long continuation.
while [[ ! -s "$RESEARCH_GATE" ]]; do
  [[ ! -s "$SWEEP/FAILED" ]] || {
    echo "research sweep failed: $SWEEP" >&2
    exit 1
  }
  sleep 30
done

"$PY" - "$RESEARCH_GATE" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
required = {
    "status": "complete",
    "selected_architecture": "codet5_large_edit",
    "concept_forge_example_weight": 0.10,
}
for key, expected in required.items():
    actual = payload.get(key)
    if actual != expected:
        raise SystemExit(
            f"invalid research gate {path}: {key}={actual!r}, expected {expected!r}"
        )
replication = payload.get("forge_nvarc_50_50_replication", {})
if replication.get("status") != "complete":
    raise SystemExit(f"invalid research gate {path}: 50/50 replication is incomplete")
metrics_path = Path(str(replication.get("metrics_path", "")))
if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
    raise SystemExit(
        f"invalid research gate {path}: missing replication metrics {metrics_path}"
    )
print(f"validated research gate: {path}")
PY

read -r MODEL_TAG CONFIG BATCH PEAK SELECTED_TARGET_STEP WARMUP_STEPS < <(
  "$PY" - "$SWEEP/selection.json" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
print(
    payload["model_tag"],
    payload["train_config"],
    payload["selected_batch"],
    payload["selected_peak_lr"],
    payload["long_schedule"]["target_step"],
    payload["long_schedule"]["warmup_steps"],
)
PY
)
TARGET_STEP="${DRM_TARGET_STEP:-$SELECTED_TARGET_STEP}"
SOURCE="$SWEEP/source_$MODEL_TAG/step_$START_STEP"
RUN="$BASE/runs/drm_w1280_${MODEL_TAG}_forge10_second_epoch_20260816"
CKROOT="$BASE/checkpoints/drm_w1280_${MODEL_TAG}_forge10_second_epoch_20260816"
RUN_ID="drm_w1280_${MODEL_TAG}_forge10_second_epoch_20260816"
PROJECT="arc2026-drm-pretrain-w1280-hybrid-forge"
RATIO="$($PY - "$PEAK" <<'PY'
import sys
print(6.0e-6 / float(sys.argv[1]))
PY
)"

mkdir -p "$RUN" "$RUN/wandb" "$RUN/torchinductor_cache" "$CKROOT"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1

mark_failed() {
  local status=$?
  printf '%s\n' "$(date --iso-8601=seconds) exit_status=$status" >"$RUN/FAILED"
  exit "$status"
}
trap mark_failed ERR

idle_polls=0
while (( idle_polls < 2 )); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -z "$busy" ]]; then idle_polls=$((idle_polls + 1)); else idle_polls=0; fi
  sleep 5
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export DISABLE_COMPILE=1
export USE_TF=0 TRANSFORMERS_NO_TF=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_MODE=online
export WANDB_PROJECT="$PROJECT"
export WANDB_RUN_ID="$RUN_ID"
export WANDB_RESUME=allow
export WANDB_RUN_GROUP="$RUN_ID"
export WANDB_DIR="$RUN/wandb"
export HF_HOME="$BASE/cache/huggingface"
# shellcheck disable=SC1090,SC1091
source "$BASE/secrets.env" 2>/dev/null || true
[[ -n "${WANDB_API_KEY:-}" ]] || { echo "WANDB_API_KEY is unavailable" >&2; exit 1; }

for path in \
  "$SOURCE" "$SWEEP/selection.json" \
  "$SWEEP/source_$MODEL_TAG/conversion_manifest.json" \
  "$MODEL/config.json" "$MODEL/tokenizer.json" "$MODEL/pytorch_model.bin" \
  "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
  "$ARCGEN/mixture_manifest.json" "$FORGE/mixture_manifest.json"; do
  [[ -s "$path" ]] || { echo "missing required artifact: $path" >&2; exit 1; }
done

if [[ ! -s "$RUN/protocol.json" ]]; then
  "$PY" - "$RUN/protocol.json" "$SOURCE" "$SWEEP/selection.json" "$TARGET_STEP" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import time

output, source, selection_path = map(Path, sys.argv[1:4])
target_step = int(sys.argv[4])
selection = json.loads(selection_path.read_text(encoding="utf-8"))
digest = hashlib.sha256()
with source.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b""):
        digest.update(chunk)
payload = {
    "status": "running",
    "source_checkpoint": str(source),
    "source_sha256": digest.hexdigest(),
    "source_step": 1600000,
    "target_step": target_step,
    "second_pass_updates": target_step - 1600000,
    "model_tag": selection["model_tag"],
    "global_batch_size": selection["selected_batch"],
    "optimizer": "adam_atan2",
    "optimizer_state_resumed_by_parameter_name": True,
    "pretrained_inherited_weights_reinitialized": False,
    "new_zero_start_parameters": [
        "support_projection_output_layer",
        "support_no_support_vector",
        "optional_edit_gate",
    ],
    "weight_decay": 0.1,
    "lr_schedule": "continuation-local warmup then cosine",
    "lr_start": 6.0e-6,
    "lr_peak": selection["selected_peak_lr"],
    "lr_warmup_steps": selection["long_schedule"]["warmup_steps"],
    "warmup_example_budget": selection["long_schedule"]["warmup_example_budget"],
    "lr_final": 6.0e-6,
    "data_paths": ["nvarc_v2", "arc_mega_8m", "arc_gen_v2", "concept_forge_train_safe"],
    "data_sampling_weights": [0.72, 0.135, 0.045, 0.10],
    "initial_data_seed_offset": 0,
    "dynamic_online_augmentation": True,
    "support_text_runtime": selection["support_text_runtime"],
    "seed": 42,
    "selection_manifest": str(selection_path),
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
temporary = output.with_name(f"{output.name}.tmp-{os.getpid()}")
temporary.write_text(text, encoding="utf-8")
os.replace(temporary, output)
print(text, end="")
PY
fi

latest_checkpoint() {
  "$PY" - "$SOURCE" "$CKROOT" "$START_STEP" "$TARGET_STEP" <<'PY'
import re
import sys
from pathlib import Path
import torch

source, root = map(Path, sys.argv[1:3])
start, target = map(int, sys.argv[3:])
candidates = [(start, source)]
for path in root.glob("step_*"):
    match = re.fullmatch(r"step_(\d+)", path.name)
    if match and start < int(match.group(1)) <= target:
        candidates.append((int(match.group(1)), path))
for step, path in sorted(candidates, reverse=True):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        continue
    states = payload.get("optimizer_state_dicts")
    if payload.get("step") == step and states and len(states[0].get("state", {})):
        print(path)
        raise SystemExit
raise SystemExit("no valid optimizer-bearing checkpoint")
PY
}

attempt=1
while (( attempt <= 100 )); do
  load="$(latest_checkpoint)"
  step="${load##*_}"
  if (( step == TARGET_STEP )); then break; fi
  if (( step == START_STEP )); then data_offset=0; else data_offset=$((step - START_STEP)); fi
  echo "[$(date -Is)] attempt=$attempt resume=$step target=$TARGET_STEP data_seed_offset=$data_offset"
  set +e
  "$PY" -m torch.distributed.run --nproc-per-node 1 \
    --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py --config-name "$CONFIG" \
    "data_paths=[$NVARC,$MEGA,$ARCGEN,$FORGE]" \
    "data_sampling_weights=[0.72,0.135,0.045,0.10]" \
    data_sampling_weight_unit=example data_seed_offset="$data_offset" epochs=10 \
    global_batch_size="$BATCH" max_steps="$TARGET_STEP" stop_after_steps="$TARGET_STEP" \
    load_checkpoint="$load" resume_checkpoint_state=true \
    resume_optimizer_allow_appended_params=false \
    checkpoint_path="$CKROOT" checkpoint_interval_steps=25000 checkpoint_keep=80 \
    save_optimizer_state=true run_name="$RUN_ID" project_name="$PROJECT" seed=42 \
    "arch.support_codet5_model_path=$MODEL" \
    "arch.support_codet5_encoder_microbatch_size=$ENCODER_MICROBATCH" \
    lr="$PEAK" lr_min_ratio="$RATIO" lr_warmup_steps="$WARMUP_STEPS" \
    lr_schedule_offset_step="$START_STEP" lr_warmup_start_ratio="$RATIO" \
    weight_decay=0.1 support_aux_loss=none support_aux_weight=0.0
  status=$?
  set -e
  if (( status != 0 )); then
    echo "[$(date -Is)] trainer exited status=$status; resuming latest valid checkpoint"
    attempt=$((attempt + 1))
    sleep 60
  fi
done

terminal="$CKROOT/step_$TARGET_STEP"
[[ -s "$terminal" ]] || { echo "terminal checkpoint is missing" >&2; exit 1; }
sha256sum "$terminal" >"$terminal.sha256"
"$PY" - "$RUN/terminal_report.json" "$terminal" <<'PY'
import json
import sys
import time
from pathlib import Path
import torch

output, checkpoint = map(Path, sys.argv[1:])
payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
optimizer = payload["optimizer_state_dicts"][0]
report = {
    "status": "complete",
    "step": payload["step"],
    "total_steps": payload["total_steps"],
    "optimizer_state_entries": len(optimizer["state"]),
    "terminal_lr": optimizer["param_groups"][0]["lr"],
    "terminal_weight_decay": optimizer["param_groups"][0]["weight_decay"],
    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, indent=2, sort_keys=True))
PY
printf '%s\n' "$(date --iso-8601=seconds) terminal=$terminal" >"$RUN/COMPLETE"
trap - ERR
echo "[hybrid-pretrain] complete terminal=$terminal"
