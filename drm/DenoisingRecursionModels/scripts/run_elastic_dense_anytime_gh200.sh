#!/usr/bin/env bash
set -Eeuo pipefail

# Dense elastic-depth x ILSD 2x2 program.  All arms retain the strongest
# observed-only edit prior and the pinned width-1024 step-20k initialization.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-$(cd "$ROOT_DIR/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
HARNESS="$ROOT_DIR/scripts/run_clockfilm_memory_architecture_screen.sh"
PROTOCOL="$ROOT_DIR/scripts/elastic_depth_ilsd_protocol.py"
VERIFIER="$ROOT_DIR/scripts/verify_elastic_depth_ilsd_step_zero.py"
WALLCLOCK_HELPER="$ROOT_DIR/scripts/run_elastic_wallclock_extension_gh200.sh"
SOURCE_CHECKPOINT="${DRM_ELASTIC_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_ELASTIC_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
EASY_DATA="${DRM_ELASTIC_EASY_DATA:-$ROOT_DIR/data/arc1_easy24_aug32}"
HARD_DATA="${DRM_ELASTIC_HARD_DATA:-$ROOT_DIR/data/arc1_easy_next24_aug32}"
OUTPUT_ROOT="${DRM_ELASTIC_OUTPUT_ROOT:-$REMOTE_BASE/runs/elastic_dense_anytime_w1024_arc1_20260731}"
SPEED_BATCHES="${DRM_ELASTIC_SPEED_BATCHES:-128 160 192 224 256}"
EVAL_BATCH="${DRM_ELASTIC_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_ELASTIC_WANDB_MODE:-online}"
ALL_ARMS="elastic_fixed elastic_variable elastic_ilsd elastic_variable_ilsd"
SPEED_TAG="gh200_v1"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

mark_blocked() {
  local status=$?
  trap - ERR INT TERM
  if [[ "$DRY_RUN" == 0 ]]; then
    mkdir -p "$OUTPUT_ROOT"
    printf '[%s] elastic dense anytime failed status=%s\n' \
      "$(date -Is)" "$status" | tee -a "$OUTPUT_ROOT/BLOCKED"
  fi
  (( status != 0 )) || status=1
  exit "$status"
}
trap mark_blocked ERR INT TERM

preflight() {
  for required in "$PYTHON_BIN" "$HARNESS" "$PROTOCOL" "$VERIFIER" \
    "$WALLCLOCK_HELPER"; do
    [[ -e "$required" ]] || { echo "missing elastic dependency: $required" >&2; return 1; }
  done
  "$PYTHON_BIN" - "$ROOT_DIR" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from models.recursive_reasoning.rm import (
    RecursiveReasoningConfig,
    elastic_recurrence_depth_for_step,
)
import pretrain
required_fields = {
    "elastic_recurrence_depths",
    "elastic_intermediate_loss_weight",
    "elastic_ilsd_weight",
    "elastic_ilsd_ramp_steps",
    "elastic_ilsd_temperature",
}
missing = required_fields - set(RecursiveReasoningConfig.model_fields)
assert not missing, f"model lacks elastic API fields: {sorted(missing)}"
assert hasattr(pretrain, "_attach_elastic_recurrence_controls")
assert [elastic_recurrence_depth_for_step([2,3,4,5,6], step) for step in range(1, 6)] == [2,3,4,5,6]
expected = {
    "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_halt_detached_eval": ((), 0.0, 0.0, 0),
    "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_halt_detached_eval": ((2,3,4,5,6), 0.0, 0.0, 0),
    "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_ilsd_halt_detached_eval": ((4,), 0.25, 0.25, 250),
    "cfg_local_arc1_easy_support_w1024_c4_edit_observed_only_elastic_depth_ilsd_halt_detached_eval": ((2,3,4,5,6), 0.25, 0.25, 250),
}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    for name, values in expected.items():
        arch = compose(config_name=name).arch
        depths = tuple(OmegaConf.select(arch, "elastic_recurrence_depths", default=[]))
        got = (
            depths,
            float(OmegaConf.select(arch, "elastic_intermediate_loss_weight", default=0.0)),
            float(OmegaConf.select(arch, "elastic_ilsd_weight", default=0.0)),
            int(OmegaConf.select(arch, "elastic_ilsd_ramp_steps", default=0)),
        )
        assert got == values, (name, got, values)
        assert int(arch.hidden_size) == 1024
        assert int(arch.H_cycles) == 3 and int(arch.L_cycles) == 4
        assert int(arch.L_layers) == 2
        assert bool(arch.dense_edit_logit_prior)
        assert str(arch.dense_edit_logit_prior_mode) == "observed_only_neutral"
print("verified elastic model/config API")
PY
  if [[ "$DRY_RUN" == 0 ]]; then
    for required in "$SOURCE_CHECKPOINT" "$EASY_DATA/train/dataset.json" \
      "$HARD_DATA/train/dataset.json"; do
      [[ -e "$required" ]] || { echo "missing elastic runtime dependency: $required" >&2; return 1; }
    done
    [[ "$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')" == "$SOURCE_SHA256" ]] || {
      echo "elastic source checkpoint SHA mismatch" >&2
      return 1
    }
  fi
}

preflight
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[dry-run] elastic API/config preflight complete; no artifacts or GPU work"
  exit 0
fi

mkdir -p "$OUTPUT_ROOT"
[[ ! -e "$OUTPUT_ROOT/BLOCKED" ]] || {
  echo "immutable elastic root is already BLOCKED: $OUTPUT_ROOT" >&2
  exit 1
}
if [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "elastic dense anytime already complete: $OUTPUT_ROOT"
  exit 0
fi
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON_BIN" "$PROTOCOL" schedule \
  --depths 2 3 4 5 6 --steps 1000 4000 \
  --output "$OUTPUT_ROOT/compute_accounting.json"

"$PYTHON_BIN" - "$OUTPUT_ROOT/program_manifest.json" "$ROOT_DIR" \
  "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" "$EASY_DATA" "$HARD_DATA" \
  "$SPEED_BATCHES" <<'PY'
import hashlib, json
from pathlib import Path
import sys

output, root_text, checkpoint, checkpoint_sha, easy, hard, batches = sys.argv[1:]
root = Path(root_text)
files = [
    root / "models/recursive_reasoning/rm.py", root / "pretrain.py",
    root / "models/losses.py", root / "finetune_checkpoint.py",
    root / "scripts/run_elastic_dense_anytime_gh200.sh",
    root / "scripts/elastic_depth_ilsd_protocol.py",
    root / "scripts/verify_elastic_depth_ilsd_step_zero.py",
    root / "scripts/run_elastic_wallclock_extension_gh200.sh",
    root / "scripts/run_clockfilm_memory_architecture_screen.sh",
]
payload = {
    "schema_version": 1,
    "purpose": "compute-matched dense fixed/elastic depth x ILSD",
    "source_checkpoint": checkpoint,
    "source_checkpoint_sha256": checkpoint_sha,
    "easy_data": easy,
    "conditional_hard_data": hard,
    "arms": ["elastic_fixed", "elastic_variable", "elastic_ilsd", "elastic_variable_ilsd"],
    "optimizer": {"name": "muon", "lr": 0.002, "base_lr": 0.0001, "momentum": 0.95},
    "ilsd": {"aux_coefficient": 0.25, "ramp_steps": 250, "temperature": 1.0},
    "speed_batches": [int(value) for value in batches.split()],
    "stage_steps": [1000, 4000],
    "code_sha256": {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    },
}
rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
path = Path(output)
if path.exists() and path.read_text() != rendered:
    raise SystemExit(f"immutable elastic manifest mismatch: {path}")
path.write_text(rendered)
PY

if [[ ! -s "$OUTPUT_ROOT/step_zero_c4_equivalence.json" ]]; then
  "$PYTHON_BIN" "$VERIFIER" \
    --checkpoint "$SOURCE_CHECKPOINT" --data-path "$EASY_DATA" \
    --output "$OUTPUT_ROOT/step_zero_c4_equivalence.json" --batch-size 4
else
  echo "[elastic] reuse real-batch C4 equivalence proof"
fi

common_env=(
  "ROOT_DIR=$ROOT_DIR" "PYTHON_BIN=$PYTHON_BIN"
  "DRM_MEMORY_DENSE_SOURCE_CHECKPOINT=$SOURCE_CHECKPOINT"
  "DRM_MEMORY_DENSE_SOURCE_SHA256=$SOURCE_SHA256"
  "DRM_OPTIMIZER=muon" "DRM_BASE_LR=0.0001" "DRM_MUON_LR=0.002"
  "DRM_MUON_MOMENTUM=0.95" "DRM_SEED=0"
)

env "${common_env[@]}" \
  "DRM_MEMORY_DATA_PATH=$EASY_DATA" "DRM_MEMORY_OUTPUT_ROOT=$OUTPUT_ROOT" \
  "DRM_MEMORY_ARMS=$ALL_ARMS" "DRM_MEMORY_BATCHES=$SPEED_BATCHES" \
  "DRM_MEMORY_SPEED_TAG=$SPEED_TAG" "DRM_MEMORY_SPEED_WARMUP_STEPS=10" \
  "DRM_MEMORY_SPEED_STEPS=25" "DRM_MEMORY_SPEED_TIMEOUT=2400" \
  "DRM_MEMORY_SPEED_WANDB_MODE=disabled" "$HARNESS" speed

"$PYTHON_BIN" "$PROTOCOL" select-batch \
  --summary "$OUTPUT_ROOT/speed/$SPEED_TAG/summary.tsv" \
  --arms $ALL_ARMS --output "$OUTPUT_ROOT/batch_selection.json"
batch="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_batch"])' "$OUTPUT_ROOT/batch_selection.json")"

run_arm_phase() {
  local data="$1" family_root="$2" arm="$3" experiment_id="$4" phase="$5"
  env "${common_env[@]}" \
    "DRM_MEMORY_DATA_PATH=$data" "DRM_MEMORY_OUTPUT_ROOT=$family_root/$arm" \
    "DRM_MEMORY_ARMS=$arm" "DRM_MEMORY_EXPERIMENT_ID=$experiment_id" \
    "DRM_MEMORY_MECHANICS_BATCH=$batch" "DRM_MEMORY_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_MEMORY_STAGE1_STEPS=1000" "DRM_MEMORY_STAGE2_STEPS=4000" \
    "DRM_MEMORY_ADAPT_EPOCHS=25000" "DRM_MEMORY_CHECKPOINT_EVERY=250" \
    "DRM_MEMORY_RECOVERY_KEEP=6" "DRM_MEMORY_RUN_EVAL=1" \
    "DRM_MEMORY_RUN_LIVE_EVAL=1" "DRM_WANDB_MODE=$WANDB_MODE" \
    "$HARNESS" "$phase"
}

EASY_ROOT="$OUTPUT_ROOT/easy24"
EASY_ID="arc1easy24_b${batch}_seed0_elastic_v1"
for arm in $ALL_ARMS; do
  run_arm_phase "$EASY_DATA" "$EASY_ROOT" "$arm" "$EASY_ID" mechanics250
done

rank_args=()
for arm in elastic_variable elastic_ilsd elastic_variable_ilsd; do
  rank_args+=(--candidate "$arm=$EASY_ROOT/$arm/mechanics/$EASY_ID/summary.json")
done
"$PYTHON_BIN" "$PROTOCOL" rank \
  --control "elastic_fixed=$EASY_ROOT/elastic_fixed/mechanics/$EASY_ID/summary.json" \
  "${rank_args[@]}" --step 1000 --output "$OUTPUT_ROOT/easy24_selection_1k.json"
winner="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$OUTPUT_ROOT/easy24_selection_1k.json")"

run_arm_phase "$EASY_DATA" "$EASY_ROOT" elastic_fixed "$EASY_ID" pilot1000
run_arm_phase "$EASY_DATA" "$EASY_ROOT" "$winner" "$EASY_ID" pilot1000
"$PYTHON_BIN" "$PROTOCOL" rank \
  --control "elastic_fixed=$EASY_ROOT/elastic_fixed/mechanics/$EASY_ID/summary.json" \
  --candidate "$winner=$EASY_ROOT/$winner/mechanics/$EASY_ID/summary.json" \
  --step 4000 --output "$OUTPUT_ROOT/easy24_promotion_4k.json"

# This timing comparison is deliberately downstream of the immutable 4k
# quality ranking.  Its extension can improve comparison fairness but cannot
# change which candidate passed the preregistered promotion gate.
WALLCLOCK_ROOT="$OUTPUT_ROOT/wallclock_match"
"$PYTHON_BIN" "$PROTOCOL" wallclock-plan \
  --control "elastic_fixed=$EASY_ROOT/elastic_fixed/mechanics/$EASY_ID/summary.json" \
  --candidate "$winner=$EASY_ROOT/$winner/mechanics/$EASY_ID/summary.json" \
  --threshold 0.03 --output "$WALLCLOCK_ROOT/plan.json"
wallclock_required="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["extension_required"]))' "$WALLCLOCK_ROOT/plan.json")"
wallclock_fast_arm="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["faster_arm"])' "$WALLCLOCK_ROOT/plan.json")"
wallclock_target="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["extension_target_step"])' "$WALLCLOCK_ROOT/plan.json")"
wallclock_extension_summary=""
if [[ "$wallclock_required" == 1 ]]; then
  wallclock_source="$EASY_ROOT/$wallclock_fast_arm/mechanics/$EASY_ID/$wallclock_fast_arm/training_state_step_4000.pt"
  wallclock_extension_root="$WALLCLOCK_ROOT/${wallclock_fast_arm}_from4000_to${wallclock_target}"
  env \
    "ROOT_DIR=$ROOT_DIR" "PYTHON_BIN=$PYTHON_BIN" \
    "DRM_ELASTIC_WALLCLOCK_ARM=$wallclock_fast_arm" \
    "DRM_ELASTIC_WALLCLOCK_TARGET_STEP=$wallclock_target" \
    "DRM_ELASTIC_WALLCLOCK_RESUME_STATE=$wallclock_source" \
    "DRM_ELASTIC_WALLCLOCK_OUTPUT_ROOT=$wallclock_extension_root" \
    "DRM_ELASTIC_WALLCLOCK_BATCH=$batch" \
    "DRM_ELASTIC_EVAL_BATCH=$EVAL_BATCH" \
    "DRM_ELASTIC_WANDB_MODE=$WANDB_MODE" \
    "DRM_ELASTIC_SOURCE_CHECKPOINT=$SOURCE_CHECKPOINT" \
    "DRM_ELASTIC_SOURCE_SHA256=$SOURCE_SHA256" \
    "DRM_ELASTIC_EASY_DATA=$EASY_DATA" \
    "$WALLCLOCK_HELPER"
  wallclock_extension_summary="$wallclock_extension_root/extension_summary.json"
fi

"$PYTHON_BIN" - "$WALLCLOCK_ROOT/plan.json" \
  "$WALLCLOCK_ROOT/summary.json" "${wallclock_extension_summary:--}" <<'PY'
import json
from pathlib import Path
import sys

plan_path, output_path, extension_path = sys.argv[1:]
plan = json.loads(Path(plan_path).read_text())
payload = {
    "schema_version": 1,
    "status": "extended" if plan["extension_required"] else "within_3_percent_no_extension",
    "quality_promotion_unchanged": True,
    "plan": plan,
}
if plan["extension_required"]:
    rows = json.loads(Path(extension_path).read_text())
    if sorted(row["weight_view"] for row in rows) != ["ema", "live"]:
        raise SystemExit("wall-clock extension requires live+EMA rows")
    seconds = {float(row["compute_seconds"]) for row in rows}
    if len(seconds) != 1:
        raise SystemExit("wall-clock extension timing rows disagree")
    extension_seconds = seconds.pop()
    fast_arm = plan["faster_arm"]; slow_arm = plan["slower_arm"]
    fast_total = plan["arms"][fast_arm]["cumulative_compute_seconds"] + extension_seconds
    slow_total = plan["arms"][slow_arm]["cumulative_compute_seconds"]
    payload.update({
        "extension_compute_seconds": extension_seconds,
        "actual_matched_cumulative_seconds": {fast_arm: fast_total, slow_arm: slow_total},
        "remaining_fraction_between_arms": max(fast_total, slow_total) / min(fast_total, slow_total) - 1.0,
        "extension_metrics": rows,
    })
else:
    payload["actual_matched_cumulative_seconds"] = {
        arm: values["cumulative_compute_seconds"]
        for arm, values in plan["arms"].items()
    }
rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
path = Path(output_path)
if path.exists() and path.read_text() != rendered:
    raise SystemExit(f"immutable wall-clock summary mismatch: {path}")
path.write_text(rendered)
PY

promoted="$("$PYTHON_BIN" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promoted"]))' "$OUTPUT_ROOT/easy24_promotion_4k.json")"
hard_ran=0
if [[ "$promoted" == 1 ]]; then
  hard_ran=1
  next_winner="next_${winner}"
  HARD_ROOT="$OUTPUT_ROOT/next24"
  HARD_ID="arc1next24_b${batch}_seed0_elastic_v1"
  for arm in next_elastic_fixed "$next_winner"; do
    run_arm_phase "$HARD_DATA" "$HARD_ROOT" "$arm" "$HARD_ID" mechanics250
    run_arm_phase "$HARD_DATA" "$HARD_ROOT" "$arm" "$HARD_ID" pilot1000
  done
  "$PYTHON_BIN" "$PROTOCOL" rank \
    --control "next_elastic_fixed=$HARD_ROOT/next_elastic_fixed/mechanics/$HARD_ID/summary.json" \
    --candidate "$next_winner=$HARD_ROOT/$next_winner/mechanics/$HARD_ID/summary.json" \
    --step 4000 --output "$OUTPUT_ROOT/next24_confirmation_4k.json"
else
  echo "[elastic] best easy24 candidate did not pass the preregistered 4k gate; skip next24"
fi

"$PYTHON_BIN" - "$OUTPUT_ROOT/COMPLETE.json" "$batch" "$winner" \
  "$promoted" "$hard_ran" "$WALLCLOCK_ROOT/summary.json" <<'PY'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
wallclock_path = Path(sys.argv[6])
wallclock = json.loads(wallclock_path.read_text())
payload = {
    "schema_version": 1,
    "status": "complete",
    "selected_batch": int(sys.argv[2]),
    "easy24_winner": sys.argv[3],
    "easy24_promoted": bool(int(sys.argv[4])),
    "next24_ran": bool(int(sys.argv[5])),
    "wallclock_match_status": wallclock["status"],
    "wallclock_match_summary": str(wallclock_path.resolve()),
}
rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if path.exists() and path.read_text() != rendered:
    raise SystemExit(f"immutable completion mismatch: {path}")
path.write_text(rendered)
PY
touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] elastic dense anytime program complete"
