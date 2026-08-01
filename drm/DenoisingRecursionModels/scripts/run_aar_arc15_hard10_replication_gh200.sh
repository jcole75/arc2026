#!/usr/bin/env bash
set -euo pipefail

# Standalone completion of the ARC 1.5 hard10 control/attack-only replication
# that the earlier easy24 persistence program never reached.

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_BASE="${DRM_REMOTE_BASE:-/lambda/nfs/east-3/arc2026-drm}"
PYTHON_BIN="${PYTHON_BIN:-$REMOTE_BASE/venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_ARC15_ATTACK_SOURCE_CHECKPOINT:-$REMOTE_BASE/checkpoints/drm_support_scaling_20kpre_20kttt_airv1000_20260719/pretrain/w1024_c4/step_20000}"
SOURCE_SHA256="${DRM_ARC15_ATTACK_SOURCE_SHA256:-a3d0461c1dcf0a5e34fbd76efdb917b89ca901cff62bec7d47dabf9392a1c5d5}"
DATA_ROOT="${DRM_ARC15_ATTACK_DATA:-$REMOTE_BASE/data/arc15_hard10_aug300}"
OUTPUT_ROOT="${DRM_ARC15_ATTACK_OUTPUT_ROOT:-$REMOTE_BASE/runs/aar_attack_arc15_hard10_replication_w1024_20260731}"
TRAIN_BATCH="${DRM_ARC15_ATTACK_BATCH:-128}"
EVAL_BATCH="${DRM_ARC15_ATTACK_EVAL_BATCH:-256}"
WANDB_MODE="${DRM_ARC15_ATTACK_WANDB_MODE:-online}"
ALLOW_QUEUE_ROOT="${DRM_ARC15_ATTACK_ALLOW_QUEUE_ROOT:-0}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

ARMS="shared_edit attack_only"
declare -A CONFIG=(
  [shared_edit]=cfg_arc15_hard10_support_w1024_c4_aar_shared_edit_eval
  [attack_only]=cfg_arc15_hard10_support_w1024_c4_aar_attack_only_edit_eval
)

FINETUNE="$ROOT_DIR/finetune_checkpoint.py"
EVALUATOR="$ROOT_DIR/evaluate_checkpoint.py"
SUMMARY="$ROOT_DIR/scripts/summarize_aar_program.py"
TRANSITIONS="$ROOT_DIR/scripts/report_aar_cell_transitions.py"

validate_protocol() {
  local output="${1:-}"
  "$PYTHON_BIN" - "$ROOT_DIR" "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" \
    "$DATA_ROOT" "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir

root = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
expected_sha = sys.argv[3]
data = Path(sys.argv[4])
output = Path(sys.argv[5]) if sys.argv[5] else None

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

required = (
    checkpoint,
    data / "train" / "dataset.json",
    data / "test" / "dataset.json",
    root / "finetune_checkpoint.py",
    root / "evaluate_checkpoint.py",
    root / "scripts" / "summarize_aar_program.py",
    root / "scripts" / "report_aar_cell_transitions.py",
)
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("missing ARC1.5 attack-replication dependency: " + ", ".join(missing))
actual_sha = sha256(checkpoint)
if actual_sha != expected_sha:
    raise SystemExit(
        f"source SHA mismatch: expected={expected_sha} actual={actual_sha}"
    )

configs = {
    "shared_edit": "cfg_arc15_hard10_support_w1024_c4_aar_shared_edit_eval",
    "attack_only": "cfg_arc15_hard10_support_w1024_c4_aar_attack_only_edit_eval",
}
arms = {}
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    for arm, name in configs.items():
        cfg = compose(config_name=name)
        arch = cfg.arch
        calls = int(arch.H_cycles) * (int(arch.L_cycles) + 1) * int(arch.L_layers)
        if (
            int(arch.hidden_size) != 1024
            or int(arch.L_layers) != 2
            or int(arch.H_cycles) != 3
            or int(arch.L_cycles) != 4
            or calls != 30
            or not bool(arch.dense_edit_logit_prior)
            or str(arch.dense_edit_logit_prior_mode) != "observed_only_neutral"
        ):
            raise SystemExit(f"invalid geometry/edit-prior contract for {arm}")
        expected_mode = "none" if arm == "shared_edit" else "attack_only"
        if str(arch.adversarial_assistant_mode) != expected_mode:
            raise SystemExit(f"invalid adversarial mode for {arm}")
        if list(cfg.evaluators[0].pass_Ks) != [1, 2, 5, 10, 32, 100, 300]:
            raise SystemExit(f"ARC1.5 AIRV-300 contract missing for {arm}")
        arms[arm] = {
            "config_name": name,
            "adversarial_assistant_mode": expected_mode,
            "transformer_calls_per_core": calls,
        }

payload = {
    "schema_version": 1,
    "purpose": "standalone_arc15_hard10_attack_only_replication",
    "source": {
        "checkpoint": str(checkpoint),
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
    },
    "data_root": str(data),
    "data_metadata_sha256": {
        "train": sha256(data / "train" / "dataset.json"),
        "test": sha256(data / "test" / "dataset.json"),
    },
    "arms": arms,
    "train_steps": [1000, 4000],
    "train_batch": 128,
    "optimizer": {
        "name": "muon",
        "muon_lr": 0.002,
        "auxiliary_lr": 0.0001,
        "momentum": 0.95,
        "weight_decay": 0.1,
    },
    "evaluation": "live+EMA AIRV-300 at steps 1000 and 4000",
    "wall_match": "extend the faster arm to the nearest 250-step boundary when cumulative training time differs by >3%",
}
text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
if output is not None:
    if output.exists() and output.read_text() != text:
        raise SystemExit(f"immutable protocol mismatch: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
print(text, end="")
PY
}

if [[ "$DRY_RUN" == 1 ]]; then
  validate_protocol
  echo "[dry-run] verified two 30-call ARC1.5 hard10 arms and AIRV-300 configs"
  echo "[dry-run] no GPU work launched"
  exit 0
fi

[[ "${DRM_ARC15_ATTACK_AUTHORIZED:-0}" == 1 ]] || {
  echo "set DRM_ARC15_ATTACK_AUTHORIZED=1 only for the authorized queue" >&2
  exit 1
}
if [[ -e "$OUTPUT_ROOT" ]]; then
  [[ "$ALLOW_QUEUE_ROOT" == 1 ]] || {
    echo "refusing non-fresh ARC1.5 attack-replication root: $OUTPUT_ROOT" >&2
    exit 1
  }
  # The queue owns its lock and log before invoking this runner.  Permit that
  # empty orchestration shell, but refuse any root containing experiment data.
  for forbidden in program_manifest.json arms completion.json COMPLETE \
    orchestrator.log wandb; do
    [[ ! -e "$OUTPUT_ROOT/$forbidden" ]] || {
      echo "refusing queue-root repair with experiment artifact: $OUTPUT_ROOT/$forbidden" >&2
      exit 1
    }
  done
fi
mkdir -p "$OUTPUT_ROOT"
exec > >(tee -a "$OUTPUT_ROOT/orchestrator.log") 2>&1
cd "$ROOT_DIR"
source "$REMOTE_BASE/secrets.env" 2>/dev/null || true
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_DIR="$OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"
validate_protocol "$OUTPUT_ROOT/program_manifest.json"

train_arm() {
  local arm="$1" target="$2" resume="$3"
  local out="$OUTPUT_ROOT/arms/$arm"
  local args=(
    "$PYTHON_BIN" "$FINETUNE"
    --config-name "${CONFIG[$arm]}"
    --checkpoint "$SOURCE_CHECKPOINT"
    --data-path "$DATA_ROOT"
    --output-dir "$out"
    --adapt-epochs 20000
    --max-steps "$target"
    --checkpoint-every 250
    --recovery-keep 24
    --ema-snapshot-steps "$target"
    --log-every 100
    --wandb-mode "$WANDB_MODE"
    --wandb-run-name "arc15_hard10_${arm}_step${target}_b${TRAIN_BATCH}_seed0"
    "global_batch_size=$TRAIN_BATCH"
    "++disable_compile=true"
    optimizer=muon
    lr=0.0001
    muon_lr=0.002
    muon_momentum=0.95
    weight_decay=0.1
    ema=true
    ema_rate=0.999
    lr_warmup_steps=0
    lr_min_ratio=1.0
    save_optimizer_state=true
    seed=0
  )
  [[ "$resume" == 1 ]] && args+=(--resume)
  "${args[@]}"
  mkdir -p "$out/reports"
  cp "$out/finetune_report.json" "$out/reports/finetune_report_step_${target}.json"
}

evaluate_arm() {
  local arm="$1" step="$2" view="$3"
  local root="$OUTPUT_ROOT/arms/$arm"
  local checkpoint="$root/step_$step"
  [[ "$view" == live ]] && checkpoint="$root/training_state_step_${step}.pt"
  local out="$root/eval_${view}_step_${step}"
  [[ -s "$out/step_${step}/metrics.json" ]] && return
  [[ ! -e "$out" ]] || {
    echo "incomplete ARC1.5 evaluation namespace: $out" >&2
    exit 1
  }
  "$PYTHON_BIN" "$EVALUATOR" \
    --config-name "${CONFIG[$arm]}" \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --step "$step" \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$DATA_ROOT]" \
    "data_paths_test=[$DATA_ROOT]" \
    eval_save_outputs='[preds,labels,inputs,puzzle_identifiers]' \
    "++disable_compile=true"
}

for arm in $ARMS; do
  train_arm "$arm" 1000 0
  for view in live ema; do evaluate_arm "$arm" 1000 "$view"; done
  train_arm "$arm" 4000 1
  for view in live ema; do evaluate_arm "$arm" 4000 "$view"; done
done

"$PYTHON_BIN" - "$OUTPUT_ROOT" <<'PY'
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
def cumulative_seconds(arm: str) -> float:
    return sum(
        float(json.loads(
            (root / "arms" / arm / "reports" / f"finetune_report_step_{step}.json").read_text()
        )["runtime_seconds"]["training_loop_including_interval_saves"])
        for step in (1000, 4000)
    )

times = {arm: cumulative_seconds(arm) for arm in ("shared_edit", "attack_only")}
faster = min(times, key=times.get)
slower = max(times, key=times.get)
ratio = times[slower] / times[faster]
target = 4000 if ratio <= 1.03 else int(math.ceil(4000 * ratio / 250) * 250)
if target > 8000:
    raise SystemExit(f"implausible wall-match target {target}; fail closed")
payload = {
    "schema_version": 1,
    "cumulative_training_seconds_to_4000": times,
    "slower_to_faster_ratio": ratio,
    "faster_arm": faster,
    "slower_arm": slower,
    "extension_required": target > 4000,
    "extension_target_step": target,
    "reference_steps": {
        faster: target,
        slower: 4000,
    },
}
(root / "wall_match_plan.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(payload, indent=2, sort_keys=True))
PY

faster="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["faster_arm"])' "$OUTPUT_ROOT/wall_match_plan.json")"
wall_target="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["extension_target_step"])' "$OUTPUT_ROOT/wall_match_plan.json")"
if (( wall_target > 4000 )); then
  train_arm "$faster" "$wall_target" 1
  for view in live ema; do evaluate_arm "$faster" "$wall_target" "$view"; done
fi

summarize_step() {
  local label="$1" shared_step="$2" attack_step="$3"
  local entries=()
  for view in live ema; do
    entries+=(
      --entry "shared_edit=$view=$OUTPUT_ROOT/arms/shared_edit/eval_${view}_step_${shared_step}/step_${shared_step}/metrics.json=$OUTPUT_ROOT/arms/shared_edit/eval_${view}_step_${shared_step}/step_${shared_step}/evaluators/ARC/candidate_diagnostics.json"
      --entry "attack_only=$view=$OUTPUT_ROOT/arms/attack_only/eval_${view}_step_${attack_step}/step_${attack_step}/metrics.json=$OUTPUT_ROOT/arms/attack_only/eval_${view}_step_${attack_step}/step_${attack_step}/evaluators/ARC/candidate_diagnostics.json"
    )
  done
  "$PYTHON_BIN" "$SUMMARY" "${entries[@]}" \
    --task-count 10 \
    --wall-match shared_edit=1 \
    --wall-match attack_only=1 \
    --output "$OUTPUT_ROOT/summary_${label}.json"
  for view in live ema; do
    "$PYTHON_BIN" "$TRANSITIONS" \
      --control "$OUTPUT_ROOT/arms/shared_edit/eval_${view}_step_${shared_step}/step_${shared_step}/predictions/all_preds.pt" \
      --candidate "attack_only=$OUTPUT_ROOT/arms/attack_only/eval_${view}_step_${attack_step}/step_${attack_step}/predictions/all_preds.pt" \
      --output "$OUTPUT_ROOT/cell_transitions_${view}_${label}.json"
  done
}

summarize_step step1000 1000 1000
summarize_step step4000 4000 4000
shared_reference="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["reference_steps"]["shared_edit"])' "$OUTPUT_ROOT/wall_match_plan.json")"
attack_reference="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["reference_steps"]["attack_only"])' "$OUTPUT_ROOT/wall_match_plan.json")"
summarize_step compute_matched "$shared_reference" "$attack_reference"

"$PYTHON_BIN" - "$OUTPUT_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
required = [
    root / "program_manifest.json",
    root / "wall_match_plan.json",
    root / "summary_step1000.json",
    root / "summary_step4000.json",
    root / "summary_compute_matched.json",
]
required += [
    root / f"cell_transitions_{view}_{label}.json"
    for view in ("live", "ema")
    for label in ("step1000", "step4000", "compute_matched")
]
missing = [str(path) for path in required if not path.is_file() or path.stat().st_size <= 0]
if missing:
    raise SystemExit("ARC1.5 replication completion contract missing: " + ", ".join(missing))
for path in required:
    json.loads(path.read_text())
payload = {
    "schema_version": 1,
    "status": "complete",
    "artifacts": [str(path) for path in required],
}
(root / "completion.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
touch "$OUTPUT_ROOT/COMPLETE"
echo "[$(date -Is)] ARC1.5 hard10 attack/control replication complete"
