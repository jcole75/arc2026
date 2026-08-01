#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SSH_KEY="${DRM_GH200_SSH_KEY:-/home/jcole75/.ssh/tpu_key}"
SSH_HOST="${DRM_GH200_SSH_HOST:-ubuntu@192.222.56.189}"
REMOTE_ROOT="${DRM_REMOTE_CHECKPOINT_ROOT:-/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
LOCAL_ROOT="${DRM_LOCAL_CHECKPOINT_ROOT:-/media/jcole75/8T/arc2026-models/drm/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k}"
RUN_ROOT="${DRM_LOCAL_RUN_ROOT:-/media/jcole75/8T/arc2026-runs}"
STEPS="${DRM_CHECKPOINT_STEPS:-600000 625000 650000 675000}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-256}"

cd "$ROOT"
[[ -x "$PY" && -r "$SSH_KEY" ]]
mkdir -p "$LOCAL_ROOT" "$RUN_ROOT"

remote_sha256() {
  local remote_path="$1"
  ssh -o BatchMode=yes -o ConnectTimeout=15 -i "$SSH_KEY" "$SSH_HOST" \
    "sha256sum '$remote_path'" | awk '{print $1}'
}

download_atomic() {
  local step="$1"
  local remote_path="$REMOTE_ROOT/step_$step"
  local local_path="$LOCAL_ROOT/step_$step"
  local partial="$local_path.partial"
  local expected actual

  expected="$(remote_sha256 "$remote_path")"
  [[ "$expected" =~ ^[0-9a-f]{64}$ ]]
  if [[ -s "$local_path" ]]; then
    actual="$(sha256sum "$local_path" | awk '{print $1}')"
    if [[ "$actual" == "$expected" ]]; then
      printf '[download] step=%s already present and verified sha256=%s\n' \
        "$step" "$expected"
      return
    fi
    printf '[download] step=%s existing checksum mismatch; replacing atomically\n' \
      "$step"
  fi

  printf '[download] %s step=%s starting\n' "$(date -Is)" "$step"
  rsync --partial --append-verify --progress \
    -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -i $SSH_KEY" \
    "$SSH_HOST:$remote_path" "$partial"
  actual="$(sha256sum "$partial" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]]
  mv -f "$partial" "$local_path"
  printf '%s  %s\n' "$expected" "$(basename "$local_path")" \
    >"$local_path.sha256"
  printf '[download] %s step=%s verified sha256=%s\n' \
    "$(date -Is)" "$step" "$expected"
}

validate_checkpoint() {
  local step="$1"
  local local_path="$LOCAL_ROOT/step_$step"
  "$PY" - "$local_path" "$step" <<'PY'
import sys
from pathlib import Path

import torch

path = Path(sys.argv[1])
expected_step = int(sys.argv[2])
payload = torch.load(path, map_location="cpu", weights_only=False)
if int(payload.get("step", -1)) != expected_step:
    raise SystemExit(f"{path}: expected step {expected_step}, got {payload.get('step')}")
state = payload.get("model_state_dict")
if not isinstance(state, dict) or not state:
    raise SystemExit(f"{path}: missing model_state_dict")
print(
    f"[validate] step={expected_step} tensors={len(state)} "
    f"optimizer_states={len(payload.get('optimizer_state_dicts') or [])}"
)
PY
}

for step in $STEPS; do
  download_atomic "$step"
  validate_checkpoint "$step"

  short_step="$((step / 1000))k"
  run="$RUN_ROOT/drm_w2048_step${short_step}_muon5k_airv300_20260730"
  if [[ -e "$run/COMPLETE" && -s "$run/summary.json" ]]; then
    printf '[eval] step=%s already complete\n' "$step"
    continue
  fi

  # Width, optimizer, and model state are identical to the proven step-575k
  # batch probe: batch 24 OOMed and batch 20 passed. Reuse batch 20 without
  # spending another probe for every checkpoint.
  mkdir -p "$run/batch_probe"
  if [[ ! -s "$run/batch_probe/selected_batch.txt" ]]; then
    printf '20\n' >"$run/batch_probe/selected_batch.txt.tmp"
    mv "$run/batch_probe/selected_batch.txt.tmp" \
      "$run/batch_probe/selected_batch.txt"
  fi

  printf '[eval] %s step=%s Muon-5k AIRV-300 starting\n' \
    "$(date -Is)" "$step"
  DRM_SOURCE_CHECKPOINT="$LOCAL_ROOT/step_$step" \
  DRM_CHECKPOINT_STEP="$step" \
  DRM_RUN_DIR="$run" \
  DRM_EVAL_BATCH_SIZE="$EVAL_BATCH" \
    bash "$ROOT/scripts/run_local_w2048_latest_muon5k_arc2.sh"
  [[ -e "$run/COMPLETE" && -s "$run/summary.json" ]]
  printf '[eval] %s step=%s complete\n' "$(date -Is)" "$step"
done

printf '[queue] completed_at=%s steps=%s\n' "$(date -Is)" "$STEPS"
