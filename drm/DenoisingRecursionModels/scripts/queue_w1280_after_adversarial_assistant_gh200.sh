#!/usr/bin/env bash
set -euo pipefail

# Completion-validating bridge from the AAR experiment into the unchanged,
# protected width-1,280 continuation. This wrapper never owns the GPU.

REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
AAR_SESSION="${DRM_AAR_SESSION:-adversarial_assistant_program}"
AAR_ROOT="${DRM_AAR_OUTPUT_ROOT:-$REMOTE_BASE/runs/adversarial_assistant_recurrence_w1024_20260730}"
WIDTH_QUEUE_SCRIPT="${DRM_W1280_QUEUE_SCRIPT:-$REMOTE_BASE/repo_dense_spatial_shape_20260729/scripts/queue_w1280_resume_after_dense_program_gh200.sh}"
WIDTH_CODE_ROOT="${DRM_W1280_CODE_ROOT:-$REMOTE_BASE/repo}"
WIDTH_CHECKPOINT_DIR="${DRM_W1280_CHECKPOINT_DIR:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/checkpoints}"
WIDTH_START_STEP="${DRM_W1280_START_STEP:-575000}"
WIDTH_TARGET_STEP="${DRM_W1280_TARGET_STEP:-1600000}"
WIDTH_TOTAL_STEPS="${DRM_W1280_TOTAL_STEPS:-1600000}"
WIDTH_BATCH_SIZE="${DRM_W1280_BATCH_SIZE:-128}"
# A resume from a newer optimizer checkpoint must never overwrite the protocol
# emitted by an earlier handoff. The default root is therefore derived from the
# exact requested start step; an explicit root may add a descriptive suffix but
# must remain in this lineage and encode the same start and target steps.
WIDTH_RUN_ROOT="${DRM_W1280_RUN_ROOT:-$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000/queued_from${WIDTH_START_STEP}_to${WIDTH_TARGET_STEP}}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"

[[ "$WIDTH_START_STEP" =~ ^[0-9]+$ && "$WIDTH_TARGET_STEP" =~ ^[0-9]+$ && "$WIDTH_TOTAL_STEPS" =~ ^[0-9]+$ && "$WIDTH_BATCH_SIZE" =~ ^[0-9]+$ ]] || {
  echo "width-1280 handoff requires numeric start/target/total/batch values" >&2
  exit 2
}
(( WIDTH_START_STEP >= 0 && WIDTH_START_STEP < WIDTH_TARGET_STEP )) || {
  echo "invalid width-1280 start step: $WIDTH_START_STEP" >&2
  exit 2
}
[[ "$WIDTH_TARGET_STEP" == 1600000 && "$WIDTH_TOTAL_STEPS" == 1600000 ]] || {
  echo "protected width-1280 handoff requires target=total=1600000" >&2
  exit 2
}
[[ "$WIDTH_BATCH_SIZE" == 128 ]] || {
  echo "protected width-1280 handoff requires batch size 128" >&2
  exit 2
}
WIDTH_LINEAGE_ROOT="$REMOTE_BASE/runs/drm_w1280_eos1_switchback_from400000"
WIDTH_ROOT_BASENAME="$(basename "$WIDTH_RUN_ROOT")"
WIDTH_ROOT_PARENT="$(dirname "$WIDTH_RUN_ROOT")"
WIDTH_ROOT_PATTERN="^queued_from${WIDTH_START_STEP}_to${WIDTH_TARGET_STEP}(_[A-Za-z0-9._-]+)?$"
[[ "$WIDTH_ROOT_PARENT" == "$WIDTH_LINEAGE_ROOT" && "$WIDTH_ROOT_BASENAME" =~ $WIDTH_ROOT_PATTERN ]] || {
  echo "width-1280 run root must be the immutable root for start step $WIDTH_START_STEP" >&2
  exit 2
}
[[ -s "$WIDTH_QUEUE_SCRIPT" ]] || {
  echo "missing protected width-1280 queue script: $WIDTH_QUEUE_SCRIPT" >&2
  exit 2
}
[[ -s "$WIDTH_CODE_ROOT/pretrain.py" && -s "$WIDTH_CODE_ROOT/scripts/run_long_pretrain_chunk.sh" ]] || {
  echo "missing protected width-1280 code root: $WIDTH_CODE_ROOT" >&2
  exit 2
}
[[ -d "$WIDTH_CHECKPOINT_DIR" ]] || {
  echo "missing protected width-1280 checkpoint directory: $WIDTH_CHECKPOINT_DIR" >&2
  exit 2
}

mkdir -p "$WIDTH_RUN_ROOT"
exec > >(tee -a "$WIDTH_RUN_ROOT/aar_handoff.log") 2>&1
echo "[$(date -Is)] width-1280 waits for valid AAR COMPLETE"

while tmux has-session -t "$AAR_SESSION" 2>/dev/null; do
  echo "[$(date -Is)] waiting for predecessor session=$AAR_SESSION"
  sleep 60
done

validate_aar_complete() {
  "$PYTHON_BIN" - "$AAR_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected_arms = {
    "shared_edit", "assistant_only", "attack_only", "aar",
    "innovation_assistant", "reconstruction_only",
}

required = (
    root / "COMPLETE",
    root / "architecture_manifest.json",
    root / "step0_equivalence.json",
    root / "batch_selection.json",
    root / "wall_match_plan.json",
    root / "wall_match.json",
    root / "easy24_telemetry_step1000.json",
    root / "easy24_cell_transitions_live_step1000.json",
    root / "easy24_cell_transitions_ema_step1000.json",
    root / "easy24_summary_step1000.json",
    root / "easy24_summary_and_promotion.json",
)
if not root.is_dir():
    raise SystemExit(f"AAR output root is not a directory: {root}")
blocked = sorted(path.name for path in root.glob("BLOCKED*"))
if blocked:
    raise SystemExit("AAR COMPLETE conflicts with blocking marker(s): " + ", ".join(blocked))
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("AAR COMPLETE contract is missing: " + ", ".join(missing))

json_paths = [path for path in required if path.suffix == ".json"]
payloads = {}
for path in json_paths:
    if path.stat().st_size <= 0:
        raise SystemExit(f"AAR completion artifact is empty: {path}")
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid AAR JSON artifact {path}: {error}")
    if not isinstance(payload, dict):
        raise SystemExit(f"AAR JSON artifact must be an object: {path}")
    payloads[path.name] = payload

manifest = payloads["architecture_manifest.json"]
step_zero = payloads["step0_equivalence.json"]
wall_plan = payloads["wall_match_plan.json"]
wall_match = payloads["wall_match.json"]
summary = payloads["easy24_summary_and_promotion.json"]
raw_summary = payloads["easy24_summary_step1000.json"]
if manifest.get("schema_version") != 1 or set(manifest.get("arms", {})) != expected_arms:
    raise SystemExit("invalid AAR architecture manifest")
if step_zero.get("schema_version") != 1 or set(step_zero.get("arms", {})) != expected_arms:
    raise SystemExit("AAR step-zero proof does not cover all manifest arms")
for arm, proof in step_zero["arms"].items():
    if not isinstance(proof, dict) or not all(
        isinstance(proof.get(name), str) and proof[name]
        for name in ("output_and_carry_sha256", "train_warmup_output_and_carry_sha256")
    ):
        raise SystemExit(f"AAR step-zero proof is incomplete for {arm}")
if not isinstance(wall_plan.get("control_target_steps"), int) or wall_plan["control_target_steps"] < 1000:
    raise SystemExit("invalid AAR wall-clock plan")
if not wall_match.get("control_wall_match_completed"):
    raise SystemExit("AAR wall-clock control comparison is incomplete")
for name, payload in (("raw", raw_summary), ("promotion", summary)):
    if payload.get("schema_version") != 1 or payload.get("task_count") != 24:
        raise SystemExit(f"invalid AAR {name} summary schema/task count")
    if set(payload.get("arms", {})) != expected_arms:
        raise SystemExit(f"AAR {name} summary does not cover all arms")
promoted = summary.get("promotion_gate", {}).get("promoted_arms")
if not isinstance(promoted, list) or any(
    arm not in {"aar", "innovation_assistant"} for arm in promoted
):
    raise SystemExit("invalid AAR promotion result")
if not promoted:
    if not (root / "COMPLETE_EASY_NEGATIVE").is_file():
        raise SystemExit("negative AAR gate lacks COMPLETE_EASY_NEGATIVE")
else:
    positive_required = (
        root / "next24_telemetry_step4000.json",
        root / "next24_summary_step1000.json",
        root / "next24_summary_step4000.json",
        root / "next24_cell_transitions_live_step1000.json",
        root / "next24_cell_transitions_ema_step1000.json",
        root / "next24_cell_transitions_live_step4000.json",
        root / "next24_cell_transitions_ema_step4000.json",
    )
    missing_positive = [
        str(path) for path in positive_required if not path.is_file()
    ]
    if missing_positive:
        raise SystemExit(
            "positive AAR confirmation is incomplete: "
            + ", ".join(missing_positive)
        )
    for path in positive_required:
        if path.stat().st_size <= 0:
            raise SystemExit(f"positive AAR artifact is empty: {path}")
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"invalid positive AAR JSON artifact {path}: {error}")
        if not isinstance(payload, dict):
            raise SystemExit(f"positive AAR JSON artifact must be an object: {path}")
    for step in (1000, 4000):
        payload = json.loads((root / f"next24_summary_step{step}.json").read_text())
        if (
            payload.get("schema_version") != 1
            or payload.get("task_count") != 24
            or set(payload.get("arms", {})) != {"shared_edit", *promoted}
        ):
            raise SystemExit(f"invalid next24 AAR summary at step {step}")
PY
}

validate_width_start_checkpoint() {
  "$PYTHON_BIN" - "$WIDTH_CHECKPOINT_DIR/step_$WIDTH_START_STEP" \
    "$WIDTH_START_STEP" "$WIDTH_TOTAL_STEPS" <<'PY'
from pathlib import Path
import sys
import torch

path = Path(sys.argv[1])
expected_step = int(sys.argv[2])
expected_total = int(sys.argv[3])
if not path.is_file():
    raise SystemExit(f"missing requested optimizer checkpoint: {path}")
try:
    payload = torch.load(path, map_location="cpu", weights_only=False)
except Exception as error:
    raise SystemExit(f"cannot load requested optimizer checkpoint {path}: {error}")
states = payload.get("optimizer_state_dicts") if isinstance(payload, dict) else None
if (
    not isinstance(payload, dict)
    or int(payload.get("step", -1)) != expected_step
    or int(payload.get("total_steps", -1)) != expected_total
    or not isinstance(states, (list, tuple))
    or not states
):
    raise SystemExit(f"invalid optimizer-bearing checkpoint: {path}")
print(f"validated optimizer checkpoint={path.name} optimizer_states={len(states)}")
PY
}

until validate_aar_complete; do
  touch "$WIDTH_RUN_ROOT/BLOCKED_INVALID_AAR_COMPLETE"
  echo "[$(date -Is)] blocked: AAR session exited without a valid completion contract"
  sleep 300
done
if [[ -e "$WIDTH_RUN_ROOT/BLOCKED_INVALID_AAR_COMPLETE" ]]; then
  mv -n "$WIDTH_RUN_ROOT/BLOCKED_INVALID_AAR_COMPLETE" \
    "$WIDTH_RUN_ROOT/RESOLVED_INVALID_AAR_COMPLETE"
fi

validate_width_start_checkpoint || {
  touch "$WIDTH_RUN_ROOT/BLOCKED_INVALID_W1280_START_CHECKPOINT"
  echo "[$(date -Is)] blocked: requested width-1280 start checkpoint is invalid" >&2
  exit 1
}

echo "[$(date -Is)] AAR contract valid; entering unchanged width-1280 queue"
DRM_W1280_PREDECESSOR_SESSION="$AAR_SESSION" \
DRM_W1280_START_STEP="$WIDTH_START_STEP" \
DRM_W1280_RUN_ROOT="$WIDTH_RUN_ROOT" \
DRM_W1280_CODE_ROOT="$WIDTH_CODE_ROOT" \
DRM_W1280_CHECKPOINT_DIR="$WIDTH_CHECKPOINT_DIR" \
DRM_W1280_BATCH_SIZE="$WIDTH_BATCH_SIZE" \
DRM_W1280_TARGET_STEP="$WIDTH_TARGET_STEP" \
DRM_W1280_TOTAL_STEPS="$WIDTH_TOTAL_STEPS" \
  exec bash "$WIDTH_QUEUE_SCRIPT"
