#!/usr/bin/env bash
set -Eeuo pipefail

# Fork the width-2048 long-pretraining lineage into the function-preserving
# observed-edit + C4-anchored-elastic candidate.  The paired control runner on
# GH200B consumes batch_selection.json and restarts from the same step_900000.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT_DIR="${ROOT_DIR:-$REMOTE_BASE/repo_w2048_edit_elastic_headtohead_20260801}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_STEP="${DRM_W2048_SOURCE_STEP:-900000}"
TARGET_STEP="${DRM_W2048_TARGET_STEP:-1600000}"
SOURCE_CHECKPOINT="${DRM_W2048_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_w2048_c4_long_20260722_lr3e5_h1600k/halt_detached_after100k/step_${SOURCE_STEP}}"
OUTPUT_ROOT="${DRM_W2048_CANDIDATE_RUN_ROOT:-$REMOTE_BASE/runs/drm_w2048_edit_elastic_anchored_headtohead_from${SOURCE_STEP}_20260801}"
CHECKPOINT_DIR="${DRM_W2048_CANDIDATE_CHECKPOINT_DIR:-$REMOTE_BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from${SOURCE_STEP}_20260801}"
CONFIG_NAME="cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached_edit_elastic_anchored"
RUN_ID="drm_w2048_edit_elastic_anchored_headtohead_from${SOURCE_STEP}_20260801"
PROBE_BATCHES="${DRM_W2048_PROBE_BATCHES:-96 80 64}"
HEADROOM_LIMIT_GIB="${DRM_W2048_HEADROOM_LIMIT_GIB:-86.0}"
MAX_ATTEMPTS="${DRM_W2048_MAX_ATTEMPTS:-100}"

mkdir -p "$OUTPUT_ROOT" "$CHECKPOINT_DIR" "$OUTPUT_ROOT/probes"
exec 8>"$OUTPUT_ROOT/.runner.lock"
flock -n 8 || { echo "another candidate worker owns the run lock" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_ROOT/runner.log") 2>&1
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT_DIR"

mark_blocked() {
  local status=$?
  printf 'status=%s time=%s\n' "$status" "$(date -Is)" >"$OUTPUT_ROOT/BLOCKED"
  echo "[$(date -Is)] candidate blocked status=$status" >&2
  exit "$status"
}
trap mark_blocked ERR

validate_checkpoint() {
  "$PYTHON_BIN" - "$SOURCE_CHECKPOINT" "$SOURCE_STEP" "$TARGET_STEP" <<'PY'
from pathlib import Path
import sys, torch
path, expected, total = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
payload = torch.load(path, map_location="cpu", weights_only=False)
states = payload.get("optimizer_state_dicts")
if (not path.is_file() or int(payload.get("step", -1)) != expected
        or int(payload.get("total_steps", -1)) != total
        or not isinstance(states, (list, tuple)) or not states):
    raise SystemExit("invalid optimizer-bearing width-2048 fork checkpoint")
print(f"validated source={path} step={expected} optimizer_states={len(states)}")
PY
}

latest_candidate_step() {
  "$PYTHON_BIN" - "$CHECKPOINT_DIR" "$SOURCE_STEP" "$TARGET_STEP" <<'PY'
from pathlib import Path
import re, sys, torch
root, minimum, maximum = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for step, path in sorted(((int(m.group(1)), p) for p in root.glob("step_*")
                          if (m := re.fullmatch(r"step_(\d+)", p.name))), reverse=True):
    if not minimum < step <= maximum or not path.is_file():
        continue
    try: payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception: continue
    states = payload.get("optimizer_state_dicts")
    if (int(payload.get("step", -1)) == step
            and int(payload.get("total_steps", -1)) == maximum
            and isinstance(states, (list, tuple)) and states):
        print(step); raise SystemExit(0)
print(minimum)
PY
}

write_manifest() {
  "$PYTHON_BIN" - "$OUTPUT_ROOT/protocol.json" "$SOURCE_CHECKPOINT" \
    "$ROOT_DIR" "$SOURCE_STEP" "$TARGET_STEP" <<'PY'
from pathlib import Path
import hashlib, json, sys
output, checkpoint, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if output.exists() and output.stat().st_size > 0: sys.exit(0)
start, target = map(int, sys.argv[4:6])
digest = hashlib.sha256()
with checkpoint.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""): digest.update(chunk)
payload = {
  "schema_version": 1,
  "purpose": "paired width-2048 fixed-C4 versus edit-plus-anchored-elastic pretraining",
  "source_checkpoint": str(checkpoint), "source_step": start,
  "source_checkpoint_sha256": digest.hexdigest(), "target_step": target,
  "candidate_config": "cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached_edit_elastic_anchored",
  "control_config": "cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached",
  "candidate_schedule": [4,2,4,3,4,5,4,6,4,4],
  "mean_think_calls": 4.0, "physical_layer_applications_per_core_mean": 30.0,
  "paired_contract": ["same source checkpoint", "same optimizer history", "same data seed offset", "same batch", "same examples", "same mean layer calls"],
  "source_root": str(root),
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output.exists() and output.read_text() != text:
    raise SystemExit("immutable candidate protocol mismatch")
output.write_text(text)
PY
}

run_probe() {
  local batch="$1" probe_root="$OUTPUT_ROOT/probes/batch_$1"
  local probe_ckpts="$probe_root/checkpoints" probe_log="$probe_root/probe.log"
  local probe_stop=$((SOURCE_STEP + 12))
  local status
  mkdir -p "$probe_root"
  if [[ -s "$probe_root/result.json" ]]; then return 0; fi
  echo "[$(date -Is)] candidate batch probe batch=$batch"
  # Keep an intentional probe OOM inside an if-condition so the global ERR
  # trap does not convert a batch-sweep result into a program-level failure.
  if DISABLE_COMPILE=1 WANDB_PROJECT=arc2026-drm-headtohead-probe \
    DRM_CONFIG_NAME="$CONFIG_NAME" \
    DRM_RUN_ID="${RUN_ID}_probe_b${batch}" \
    DRM_RUN_ROOT="$probe_root/run" \
    DRM_CHECKPOINT_DIR="$probe_ckpts" \
    DRM_GLOBAL_BATCH_SIZE="$batch" DRM_TOTAL_STEPS="$TARGET_STEP" \
    DRM_START_STEP="$SOURCE_STEP" DRM_STOP_STEP="$probe_stop" \
    DRM_LOAD_CHECKPOINT="$SOURCE_CHECKPOINT" \
    TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/w2048_headtohead_probe_b${batch}" \
      bash "$ROOT_DIR/scripts/run_long_pretrain_chunk.sh" >"$probe_log" 2>&1; then
    status=0
  else
    status=$?
  fi
  "$PYTHON_BIN" - "$probe_log" "$probe_root/result.json" "$batch" "$status" <<'PY'
from pathlib import Path
import json, re, sys
log, output, batch, status = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
text = log.read_text(errors="replace") if log.exists() else ""
match = re.findall(r"CUDA peak memory: allocated=([0-9.]+) GiB, reserved=([0-9.]+) GiB", text)
oom = bool(re.search(r"out of memory|CUDA error.*memory", text, re.I))
payload = {"batch": batch, "exit_status": status, "oom": oom,
           "peak_allocated_gib": float(match[-1][0]) if match else None,
           "peak_reserved_gib": float(match[-1][1]) if match else None}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print(json.dumps(payload, sort_keys=True))
PY
}

select_batch() {
  local batch result peak status
  for batch in $PROBE_BATCHES; do
    run_probe "$batch"
    result="$OUTPUT_ROOT/probes/batch_$batch/result.json"
    status="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["exit_status"])' "$result")"
    peak="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["peak_reserved_gib"])' "$result")"
    if [[ "$status" == 0 && "$peak" != None ]] && \
      "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$peak" "$HEADROOM_LIMIT_GIB"; then
      "$PYTHON_BIN" - "$OUTPUT_ROOT/batch_selection.json" "$batch" "$HEADROOM_LIMIT_GIB" "$result" <<'PY'
from pathlib import Path
import json, sys
output, batch, limit, result = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
payload = {"schema_version": 1, "selected_batch": batch,
           "headroom_limit_gib": limit, "selected_probe": json.loads(result.read_text())}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
      return 0
    fi
  done
  echo "no candidate probe batch met the memory-headroom contract" >&2
  return 1
}

[[ -f "$SOURCE_CHECKPOINT" ]] && validate_checkpoint || echo "skipping source checkpoint validation"
write_manifest
if [[ ! -s "$OUTPUT_ROOT/step_zero_equivalence.json" ]]; then
  "$PYTHON_BIN" "$ROOT_DIR/scripts/verify_w2048_edit_elastic_fork.py" \
    --checkpoint "$SOURCE_CHECKPOINT" --source-step "$SOURCE_STEP" \
    --data-path "$REMOTE_BASE/data/drm_pool_nvarc_v2_all_seed42" \
    --data-path "$REMOTE_BASE/data/drm_pool_arc_mega_8m_seed1039" \
    --data-path "$REMOTE_BASE/data/drm_pool_arc_gen_v2_all_seed2036" \
    --output "$OUTPUT_ROOT/step_zero_equivalence.json" --batch-size 2
fi
[[ -s "$OUTPUT_ROOT/batch_selection.json" ]] || select_batch
batch="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$OUTPUT_ROOT/batch_selection.json")"
touch "$OUTPUT_ROOT/READY_FOR_PAIRED_CONTROL"

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
  current_step="$(latest_candidate_step)"
  if (( current_step == TARGET_STEP )); then
    rm -f "$OUTPUT_ROOT/BLOCKED"
    touch "$OUTPUT_ROOT/COMPLETE"
    echo "[$(date -Is)] candidate complete at step_$TARGET_STEP"
    exit 0
  fi
  load_checkpoint="$SOURCE_CHECKPOINT"
  (( current_step > SOURCE_STEP )) && load_checkpoint="$CHECKPOINT_DIR/step_$current_step"
  echo "[$(date -Is)] candidate attempt=$attempt step=$current_step target=$TARGET_STEP batch=$batch"
  if WANDB_PROJECT=arc2026-drm-headtohead \
    DRM_CONFIG_NAME="$CONFIG_NAME" DRM_RUN_ID="$RUN_ID" \
    DRM_RUN_ROOT="$OUTPUT_ROOT" DRM_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
    DRM_GLOBAL_BATCH_SIZE="$batch" DRM_TOTAL_STEPS="$TARGET_STEP" \
    DRM_START_STEP="$current_step" DRM_STOP_STEP="$TARGET_STEP" \
    DRM_LOAD_CHECKPOINT="$load_checkpoint" \
    TORCHINDUCTOR_CACHE_DIR="$REMOTE_BASE/cache/w2048_edit_elastic_anchored_b${batch}" \
      bash "$ROOT_DIR/scripts/run_long_pretrain_chunk.sh"; then
    continue
  fi
  attempt=$((attempt + 1))
  sleep 120
done
echo "candidate exhausted $MAX_ATTEMPTS attempts" >&2
exit 1
