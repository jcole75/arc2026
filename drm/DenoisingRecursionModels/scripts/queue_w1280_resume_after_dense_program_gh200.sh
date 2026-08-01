#!/usr/bin/env bash
set -euo pipefail

# Resume the protected width-1280 pretraining lineage after the dense-prior
# experiment queue. The model code and data pools remain those of the original
# immutable long-pretraining run; this script only provides durable handoff,
# validation, and retry orchestration.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
TRAIN_ROOT="${DRM_W1280_CODE_ROOT:-$REMOTE_BASE/repo}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
PREDECESSOR_SESSION="${DRM_W1280_PREDECESSOR_SESSION:-dense_spatial_shape_queue}"
CONFIG_NAME="${DRM_W1280_CONFIG_NAME:-cfg_pretrain_support_idfree_w1280_c4_long_lr6e5_halt_detached}"
RUN_ID="${DRM_W1280_RUN_ID:-drm_w1280_eos1_switchback_from400000_from500000_to1600000}"
RUN_ROOT="${DRM_W1280_RUN_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from500000_to1600000}"
CHECKPOINT_DIR="${DRM_W1280_CHECKPOINT_DIR:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
START_STEP="${DRM_W1280_START_STEP:-500000}"
TARGET_STEP="${DRM_W1280_TARGET_STEP:-1600000}"
TOTAL_STEPS="${DRM_W1280_TOTAL_STEPS:-1600000}"
GLOBAL_BATCH_SIZE="${DRM_W1280_BATCH_SIZE:-128}"
MAX_ATTEMPTS="${DRM_W1280_MAX_ATTEMPTS:-100}"
RETRY_DELAY_SECONDS="${DRM_W1280_RETRY_DELAY_SECONDS:-300}"
EXPECTED_RM_SHA256="${DRM_W1280_RM_SHA256:-$(sha256sum "$CHECKPOINT_DIR/rm.py" | awk '{print $1}')}"
EXPECTED_LOSSES_SHA256="${DRM_W1280_LOSSES_SHA256:-$(sha256sum "$CHECKPOINT_DIR/losses.py" | awk '{print $1}')}"

if (( START_STEP < 0 || TARGET_STEP <= START_STEP || TARGET_STEP != TOTAL_STEPS )); then
  echo "invalid width-1280 schedule start=$START_STEP target=$TARGET_STEP total=$TOTAL_STEPS" >&2
  exit 2
fi
if (( GLOBAL_BATCH_SIZE <= 0 || MAX_ATTEMPTS <= 0 || RETRY_DELAY_SECONDS < 0 )); then
  echo "invalid batch/retry settings" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT" "$CHECKPOINT_DIR"
exec 8>"$RUN_ROOT/.resume.lock"
if ! flock -n 8; then
  echo "another width-1280 resume worker already holds $RUN_ROOT/.resume.lock" >&2
  exit 1
fi
exec > >(tee -a "$RUN_ROOT/queue_and_resume.log") 2>&1

wait_for_session_end() {
  while tmux has-session -t "$PREDECESSOR_SESSION" 2>/dev/null; do
    echo "[$(date -Is)] waiting for predecessor session=$PREDECESSOR_SESSION"
    sleep 60
  done
}

wait_for_gpu() {
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
    grep -q '[0-9]'; do
    echo "[$(date -Is)] waiting for GH200 GPU ownership"
    sleep 30
  done
}

validate_source_contract() {
  local actual_rm actual_losses
  for path in \
    "$PYTHON_BIN" \
    "$TRAIN_ROOT/pretrain.py" \
    "$TRAIN_ROOT/scripts/run_long_pretrain_chunk.sh" \
    "$CHECKPOINT_DIR/rm.py" \
    "$CHECKPOINT_DIR/losses.py"; do
    if [[ ! -s "$path" ]]; then
      echo "missing width-1280 source-contract path: $path" >&2
      return 1
    fi
  done
  actual_rm="$(sha256sum "$TRAIN_ROOT/models/recursive_reasoning/rm.py" | awk '{print $1}')"
  actual_losses="$(sha256sum "$TRAIN_ROOT/models/losses.py" | awk '{print $1}')"
  if [[ "$actual_rm" != "$EXPECTED_RM_SHA256" ]]; then
    echo "width-1280 rm.py differs from its checkpoint snapshot" >&2
    return 1
  fi
  if [[ "$actual_losses" != "$EXPECTED_LOSSES_SHA256" ]]; then
    echo "width-1280 losses.py differs from its checkpoint snapshot" >&2
    return 1
  fi
}

latest_valid_checkpoint() {
  "$PYTHON_BIN" - "$CHECKPOINT_DIR" "$START_STEP" "$TARGET_STEP" <<'PY'
from pathlib import Path
import re
import sys
import torch

root = Path(sys.argv[1])
minimum = int(sys.argv[2])
maximum = int(sys.argv[3])
candidates = []
for path in root.glob("step_*"):
    match = re.fullmatch(r"step_(\d+)", path.name)
    if match:
        step = int(match.group(1))
        if minimum <= step <= maximum and path.is_file():
            candidates.append((step, path))
for expected, path in sorted(candidates, reverse=True):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        continue
    states = payload.get("optimizer_state_dicts")
    if (
        int(payload.get("step", -1)) == expected
        and int(payload.get("total_steps", -1)) == maximum
        and isinstance(states, (list, tuple))
        and states
    ):
        print(expected)
        raise SystemExit(0)
raise SystemExit("no valid optimizer checkpoint in requested range")
PY
}

write_protocol() {
  local resume_step="$1"
  "$PYTHON_BIN" - \
    "$RUN_ROOT/protocol.json" \
    "$TRAIN_ROOT" \
    "$CHECKPOINT_DIR/step_$resume_step" \
    "$resume_step" \
    "$TARGET_STEP" \
    "$TOTAL_STEPS" \
    "$GLOBAL_BATCH_SIZE" \
    "$CONFIG_NAME" \
    "$EXPECTED_RM_SHA256" \
    "$EXPECTED_LOSSES_SHA256" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

(
    output_text,
    source_text,
    checkpoint_text,
    start_text,
    target_text,
    total_text,
    batch_text,
    config_name,
    rm_sha,
    losses_sha,
) = sys.argv[1:]
output = Path(output_text)
checkpoint = Path(checkpoint_text)

def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "sha256": digest.hexdigest(),
    }

payload = {
    "schema_version": 1,
    "source_root": source_text,
    "resume_checkpoint": fingerprint(checkpoint),
    "start_step": int(start_text),
    "target_step": int(target_text),
    "total_steps": int(total_text),
    "global_batch_size": int(batch_text),
    "config_name": config_name,
    "rm_sha256": rm_sha,
    "losses_sha256": losses_sha,
    "data_sampling_weights": [0.80, 0.15, 0.05],
}
serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != serialized:
    raise SystemExit(f"refusing to replace mismatched protocol: {output}")
output.write_text(serialized)
print(serialized, end="")
PY
}

echo "[$(date -Is)] queued width-1280 resume after $PREDECESSOR_SESSION"
wait_for_session_end
wait_for_gpu
validate_source_contract

current_step="$(latest_valid_checkpoint)"
if (( current_step == TARGET_STEP )); then
  touch "$RUN_ROOT/COMPLETE_1600000"
  echo "[$(date -Is)] width-1280 target already complete"
  exit 0
fi
write_protocol "$current_step"

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
  wait_for_gpu
  current_step="$(latest_valid_checkpoint)"
  if (( current_step == TARGET_STEP )); then
    touch "$RUN_ROOT/COMPLETE_1600000"
    echo "[$(date -Is)] width-1280 continuation complete"
    exit 0
  fi
  echo "[$(date -Is)] width-1280 attempt=$attempt resume=$current_step target=$TARGET_STEP"
  if DRM_CONFIG_NAME="$CONFIG_NAME" \
    DRM_RUN_ID="$RUN_ID" \
    DRM_RUN_ROOT="$RUN_ROOT" \
    DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    DRM_GLOBAL_BATCH_SIZE="$GLOBAL_BATCH_SIZE" \
    DRM_TOTAL_STEPS="$TOTAL_STEPS" \
    DRM_START_STEP="$current_step" \
    DRM_STOP_STEP="$TARGET_STEP" \
    DRM_LOAD_CHECKPOINT="$CHECKPOINT_DIR/step_$current_step" \
    TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/torchinductor_drm_w1280_c4_b128" \
      bash "$TRAIN_ROOT/scripts/run_long_pretrain_chunk.sh"; then
    current_step="$(latest_valid_checkpoint)"
    if (( current_step == TARGET_STEP )); then
      touch "$RUN_ROOT/COMPLETE_1600000"
      echo "[$(date -Is)] width-1280 continuation complete checkpoint=step_$current_step"
      exit 0
    fi
  fi
  echo "[$(date -Is)] width-1280 attempt=$attempt exited before target; retrying"
  attempt=$((attempt + 1))
  sleep "$RETRY_DELAY_SECONDS"
done

echo "width-1280 continuation exhausted $MAX_ATTEMPTS attempts" >&2
exit 1
