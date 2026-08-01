#!/usr/bin/env bash
set -Eeuo pipefail

# GH200B companion: keep the existing control productive until GH200A proves
# the candidate and selects a safe batch, then fork the fixed-C4 control from
# the exact same step_900000 and run to the exact same target.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_w2048_edit_elastic_headtohead_20260801}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
OLD_SESSION="${DRM_W2048_OLD_SESSION:-drm_w2048_halt_detached_after100k}"
SOURCE_STEP="${DRM_W2048_SOURCE_STEP:-900000}"
TARGET_STEP="${DRM_W2048_TARGET_STEP:-1600000}"
SOURCE_CHECKPOINT="${DRM_W2048_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_${SOURCE_STEP}}"
CANDIDATE_ROOT="${DRM_W2048_CANDIDATE_RUN_ROOT:-$REMOTE_BASE/runs/drm_w2048_edit_elastic_anchored_headtohead_from${SOURCE_STEP}_20260801}"
OUTPUT_ROOT="${DRM_W2048_CONTROL_RUN_ROOT:-$REMOTE_BASE/runs/drm_w2048_fixed_c4_headtohead_from${SOURCE_STEP}_20260801}"
CHECKPOINT_DIR="${DRM_W2048_CONTROL_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/drm_w2048_fixed_c4_headtohead_from${SOURCE_STEP}_20260801}"
CONFIG_NAME="cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached"
RUN_ID="drm_w2048_fixed_c4_headtohead_from${SOURCE_STEP}_20260801"
MAX_ATTEMPTS="${DRM_W2048_MAX_ATTEMPTS:-100}"

mkdir -p "$OUTPUT_ROOT" "$CHECKPOINT_DIR"
exec 8>"$OUTPUT_ROOT/.runner.lock"
flock -n 8 || { echo "another paired-control worker owns the run lock" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/runner.log") 2>&1

trap 'status=$?; printf "status=%s time=%s\n" "$status" "$(date -Is)" >"$OUTPUT_ROOT/BLOCKED"; exit "$status"' ERR

validate_checkpoint() {
  "$PYTHON_BIN" - "$1" "$2" "$TARGET_STEP" <<'PY'
from pathlib import Path
import sys, torch
path, expected, total = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if not path.is_file(): raise SystemExit(1)
x=torch.load(path,map_location="cpu",weights_only=False); states=x.get("optimizer_state_dicts")
if (int(x.get("step",-1)) != expected or int(x.get("total_steps",-1)) != total
        or not isinstance(states,(list,tuple)) or not states): raise SystemExit("invalid checkpoint")
PY
}

latest_step() {
  "$PYTHON_BIN" - "$CHECKPOINT_DIR" "$SOURCE_STEP" "$TARGET_STEP" <<'PY'
from pathlib import Path
import re,sys,torch
root,lo,hi=Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
for step,p in sorted(((int(m.group(1)),p) for p in root.glob("step_*") if (m:=re.fullmatch(r"step_(\d+)",p.name))),reverse=True):
 if not lo < step <= hi: continue
 try: x=torch.load(p,map_location="cpu",weights_only=False)
 except Exception: continue
 s=x.get("optimizer_state_dicts")
 if int(x.get("step",-1))==step and int(x.get("total_steps",-1))==hi and isinstance(s,(list,tuple)) and s:
  print(step); raise SystemExit
print(lo)
PY
}

echo "[$(date -Is)] paired control armed; current control remains active until candidate batch selection"
while [[ ! -s "$CANDIDATE_ROOT/batch_selection.json" ]]; do sleep 30; done
validate_checkpoint "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
batch="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$CANDIDATE_ROOT/batch_selection.json")"

if tmux has-session -t "$OLD_SESSION" 2>/dev/null; then
  echo "[$(date -Is)] stopping original control only after paired contract is ready; batch=$batch"
  tmux send-keys -t "$OLD_SESSION:0.0" C-c
  for _ in $(seq 1 120); do
    if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then break; fi
    sleep 2
  done
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
    echo "old control GPU child did not stop cleanly" >&2; exit 1
  fi
  tmux kill-session -t "$OLD_SESSION" 2>/dev/null || true
fi

"$PYTHON_BIN" - "$OUTPUT_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$batch" <<'PY'
from pathlib import Path
import json,sys
out,source,batch=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
out.write_text(json.dumps({"schema_version":1,"arm":"fixed_c4_control","source_checkpoint":source,
 "source_step":900000,"target_step":1600000,"global_batch_size":batch,
 "data_seed_offset":900000,"paired_candidate":"edit_observed_only_plus_c4_anchored_elastic"},indent=2,sort_keys=True)+"\n")
PY
touch "$OUTPUT_ROOT/READY"

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
  current="$(latest_step)"
  if (( current == TARGET_STEP )); then
    rm -f "$OUTPUT_ROOT/BLOCKED"; touch "$OUTPUT_ROOT/COMPLETE"
    echo "[$(date -Is)] paired fixed-C4 control complete"; exit 0
  fi
  load="$SOURCE_CHECKPOINT"; (( current > SOURCE_STEP )) && load="$CHECKPOINT_DIR/step_$current"
  echo "[$(date -Is)] paired control attempt=$attempt step=$current target=$TARGET_STEP batch=$batch"
  if WANDB_PROJECT=arc2026-drm-headtohead \
    DRM_CONFIG_NAME="$CONFIG_NAME" DRM_RUN_ID="$RUN_ID" \
    DRM_RUN_ROOT="$OUTPUT_ROOT" DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    DRM_GLOBAL_BATCH_SIZE="$batch" DRM_TOTAL_STEPS="$TARGET_STEP" \
    DRM_START_STEP="$current" DRM_STOP_STEP="$TARGET_STEP" DRM_LOAD_CHECKPOINT="$load" \
    TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/w2048_fixed_c4_paired_b${batch}" \
      bash "$ROOT_DIR/scripts/run_long_pretrain_chunk.sh"; then continue; fi
  attempt=$((attempt + 1)); sleep 120
done
echo "paired control exhausted retries" >&2; exit 1
