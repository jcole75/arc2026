#!/usr/bin/env bash
set -euo pipefail

# Controlled follow-up to the width-1280 staged holdout30 run. Every new TTT
# arm resets from the same step-1.6M source. The ladder isolates, in order:
#   1. NVARC's 200-step TTT warmup,
#   2. complete-puzzle dynamic-online leave-one-out support batching, and
#   3. NVARC's H_cycles=4 during TTT.
# Every adapted checkpoint is then evaluated at both H3 and H4, which isolates
# the inference-only recurrence effect without changing AIRV data or NFE.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PYTHON_BIN="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXTERNAL="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
UPSTREAM_RUN="${DRM_UPSTREAM_RUN:-$EXTERNAL/arc2026-runs/drm_w1280_step1600k_holdout30_staged_all_20260812}"
RUN_ROOT="${DRM_RUN_ROOT:-$EXTERNAL/arc2026-runs/drm_w1280_nvarc_ttt_inference_ablation_20260812}"
READY_MARKER="${DRM_REVIEW_READY_MARKER:-$RUN_ROOT/REVIEW_READY}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-$EXTERNAL/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
SOURCE_SHA256="${DRM_SOURCE_SHA256:-d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00}"
CONTROL_CHECKPOINT="${DRM_CONTROL_CHECKPOINT:-$UPSTREAM_RUN/stage1/all/output/cohorts/cohort_0000/runs/1afdd5e1ace28352466ded237507989c694dd0308d7850ab4280f1cd3b547d07/adapt/step_3500}"
CONTROL_SHA256="${DRM_CONTROL_SHA256:-5c83fa31ef5fdbc42b3922d11a469d39e241cf881d80ffe85306cec39e6510ce}"
CONTROL_REPORT="$(dirname "$CONTROL_CHECKPOINT")/finetune_report.json"
TTT_DATA="${DRM_TTT_DATA:-$UPSTREAM_RUN/stage1/all/output/cohorts/cohort_0000/data/ttt}"
AIRV_DATA="${DRM_AIRV_DATA:-$UPSTREAM_RUN/stage1/all/output/cohorts/cohort_0000/data/airv}"
DATA_ROOT="${DRM_HOLDOUT30_ROOT:-/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test}"
CHALLENGES="$DATA_ROOT/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="$DATA_ROOT/arc-agi-2_evaluation_holdout30_solutions.json"
CHALLENGE_SHA256="${DRM_CHALLENGE_SHA256:-5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c}"
CONFIG="${DRM_CONFIG_NAME:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval}"
TTT_STEPS="${DRM_TTT_STEPS:-3500}"
TTT_BATCH="${DRM_TTT_BATCH_SIZE:-12}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-32}"
SEED="${DRM_SEED:-20260811}"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/launcher.lock"
if ! flock -n 9; then
  echo "another W1280 NVARC ablation launcher owns $RUN_ROOT" >&2
  exit 0
fi
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

write_queue_status() {
  local status="$1"
  "$PYTHON_BIN" - "$RUN_ROOT/queue_status.json" "$status" "$UPSTREAM_RUN/COMPLETE" "$READY_MARKER" <<'PY_QUEUE_STATUS'
import json
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
payload = {
    "format_version": 1,
    "status": sys.argv[2],
    "upstream_complete_marker": sys.argv[3],
    "review_ready_marker": sys.argv[4],
    "updated_unix": time.time(),
}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY_QUEUE_STATUS
}

queue_completed=false
record_failure() {
  local return_code=$?
  if (( return_code != 0 )) && [[ "$queue_completed" != true ]]; then
    write_queue_status failed || true
  fi
}
trap record_failure EXIT

write_queue_status queued
while ! test -f "$UPSTREAM_RUN/COMPLETE" || ! test -f "$READY_MARKER"; do
  echo "[$(date -Is)] waiting: upstream_complete=$(test -f "$UPSTREAM_RUN/COMPLETE" && echo yes || echo no) review_ready=$(test -f "$READY_MARKER" && echo yes || echo no)"
  sleep 30
done
write_queue_status waiting_for_gpu

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] waiting for the local CUDA device to become idle"
  sleep 30
done
write_queue_status running

test "$(findmnt -n -o TARGET -T "$EXTERNAL")" = "$EXTERNAL"
test -x "$PYTHON_BIN"
for required in \
  "$SOURCE_CHECKPOINT" "$CONTROL_CHECKPOINT" "$CONTROL_REPORT" \
  "$TTT_DATA/train/dataset.json" "$AIRV_DATA/test/dataset.json" \
  "$CHALLENGES" "$SOLUTIONS"; do
  test -s "$required" || { echo "missing required input: $required" >&2; exit 1; }
done
echo "$SOURCE_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -
echo "$CONTROL_SHA256  $CONTROL_CHECKPOINT" | sha256sum -c -
echo "$CHALLENGE_SHA256  $CHALLENGES" | sha256sum -c -

cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NUMBA_CACHE_DIR="$RUN_ROOT/cache/numba"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/cache/torchinductor"
mkdir -p "$NUMBA_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$RUN_ROOT/adapt" "$RUN_ROOT/evals"

"$PYTHON_BIN" - "$CONTROL_REPORT" "$SOURCE_CHECKPOINT" "$TTT_STEPS" "$TTT_BATCH" "$SEED" <<'PY_CONTROL_PREFLIGHT'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
assert report["source"]["checkpoint"] == sys.argv[2]
assert adaptation["optimizer_steps"] == int(sys.argv[3])
assert adaptation["global_batch_size"] == int(sys.argv[4])
assert config["seed"] == int(sys.argv[5])
assert config["lr_warmup_steps"] == 0
assert config["optimizer"] == "adam_atan2"
assert config["lr"] == 1e-4 and config["lr_min_ratio"] == 1.0
assert config["arch"]["H_cycles"] == 3 and config["arch"]["L_cycles"] == 4
assert adaptation["online_train_steps"] is None
assert adaptation["support_complete_puzzles"] is False
PY_CONTROL_PREFLIGHT

"$PYTHON_BIN" - "$RUN_ROOT/protocol.json" "$SOURCE_CHECKPOINT" "$SOURCE_SHA256" "$CONTROL_CHECKPOINT" "$CONTROL_SHA256" "$TTT_DATA" "$AIRV_DATA" "$CHALLENGES" "$CHALLENGE_SHA256" "$SOLUTIONS" "$TTT_STEPS" "$TTT_BATCH" "$SEED" "$CONFIG" <<'PY_PROTOCOL'
import hashlib
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
runtime_files = [
    Path("finetune_checkpoint.py"),
    Path("evaluate_checkpoint.py"),
    Path("kaggle_drm_runner.py"),
    Path("pretrain.py"),
    Path("puzzle_dataset.py"),
    Path("evaluators/arc.py"),
    Path("models/recursive_reasoning/rm.py"),
]
payload = {
    "format_version": 1,
    "experiment": "w1280_nvarc_ttt_inference_ablation",
    "source_checkpoint": sys.argv[2],
    "source_checkpoint_sha256": sys.argv[3],
    "reused_control_checkpoint": sys.argv[4],
    "reused_control_checkpoint_sha256": sys.argv[5],
    "ttt_data": sys.argv[6],
    "airv_data": sys.argv[7],
    "challenge_path": sys.argv[8],
    "challenge_sha256": sys.argv[9],
    "solutions_path": sys.argv[10],
    "config_name": sys.argv[14],
    "label_usage": "holdout labels used only for post-run diagnostic scoring",
    "shared_controls": {
        "source_step": 1600000,
        "optimizer_steps": int(sys.argv[11]),
        "batch_size": int(sys.argv[12]),
        "optimizer": "adam_atan2",
        "learning_rate": 1e-4,
        "lr_min_ratio": 1.0,
        "ema_rate": 0.999,
        "seed": int(sys.argv[13]),
        "airv_augmentations": 8,
        "diffusion_inference_steps": 16,
    },
    "arms": {
        "legacy_flat_h3": {"sampling": "materialized_epochs", "warmup_steps": 0, "ttt_h_cycles": 3, "reused": True},
        "legacy_warm200_h3": {"sampling": "materialized_epochs", "warmup_steps": 200, "ttt_h_cycles": 3, "reused": False},
        "atomic_warm200_h3": {"sampling": "online_complete_puzzles", "warmup_steps": 200, "ttt_h_cycles": 3, "reused": False},
        "atomic_warm200_h4": {"sampling": "online_complete_puzzles", "warmup_steps": 200, "ttt_h_cycles": 4, "reused": False},
    },
    "evaluation_h_cycles": [3, 4],
    "runtime_sha256": {
        str(item): hashlib.sha256(item.read_bytes()).hexdigest()
        for item in runtime_files
    },
}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY_PROTOCOL

validate_adaptation() {
  local arm="$1"
  local mode="$2"
  local warmup="$3"
  local train_h="$4"
  local report="$RUN_ROOT/adapt/$arm/finetune_report.json"
  "$PYTHON_BIN" - "$report" "$SOURCE_CHECKPOINT" "$TTT_STEPS" "$TTT_BATCH" "$SEED" "$mode" "$warmup" "$train_h" <<'PY_VALIDATE_ADAPT'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
adaptation = report["adaptation"]
config = adaptation["config"]
online = sys.argv[6] == "online_complete_puzzles"
assert report["source"]["checkpoint"] == sys.argv[2]
assert adaptation["optimizer_steps"] == int(sys.argv[3])
assert adaptation["global_batch_size"] == int(sys.argv[4])
assert config["seed"] == int(sys.argv[5])
assert config["lr_warmup_steps"] == int(sys.argv[7])
assert config["arch"]["H_cycles"] == int(sys.argv[8])
assert config["arch"]["L_cycles"] == 4
assert config["optimizer"] == "adam_atan2"
assert config["lr"] == 1e-4 and config["lr_min_ratio"] == 1.0
assert config["augment_train"] is True
assert adaptation["online_train_steps"] == (int(sys.argv[3]) if online else None)
assert adaptation["support_complete_puzzles"] is online
assert Path(adaptation["checkpoint"]).is_file()
PY_VALIDATE_ADAPT
}

train_arm() {
  local arm="$1"
  local mode="$2"
  local warmup="$3"
  local train_h="$4"
  local out="$RUN_ROOT/adapt/$arm"
  local checkpoint="$out/step_$TTT_STEPS"
  if test -s "$checkpoint" && test -s "$out/finetune_report.json"; then
    validate_adaptation "$arm" "$mode" "$warmup" "$train_h"
    return
  fi
  mkdir -p "$out"
  local -a budget_args
  if test "$mode" = online_complete_puzzles; then
    budget_args=(--online-steps "$TTT_STEPS")
  else
    budget_args=(--adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS")
  fi
  local -a resume_args=()
  if test -s "$out/latest_training_state.json"; then
    resume_args=(--resume)
  fi
  echo "[$(date -Is)] adapting arm=$arm mode=$mode warmup=$warmup train_h=$train_h"
  "$PYTHON_BIN" -u finetune_checkpoint.py \
    --config-name "$CONFIG" \
    --checkpoint "$SOURCE_CHECKPOINT" \
    --data-path "$TTT_DATA" \
    --output-dir "$out" \
    "${budget_args[@]}" \
    "${resume_args[@]}" \
    --log-every 25 \
    --checkpoint-every 500 \
    --recovery-keep 1 \
    --wandb-mode disabled \
    --ema-rate 0.999 \
    "global_batch_size=$TTT_BATCH" \
    "lr_warmup_steps=$warmup" \
    "seed=$SEED" \
    eval_interval=null checkpoint_every_eval=false save_optimizer_state=false \
    eval_trajectory_mode=off support_aux_loss=none support_aux_weight=0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
    optimizer=adam_atan2 lr=1e-4 lr_min_ratio=1.0 \
    "arch.H_cycles=$train_h"
  test -s "$checkpoint"
  validate_adaptation "$arm" "$mode" "$warmup" "$train_h"
}

train_arm legacy_warm200_h3 materialized_epochs 200 3
train_arm atomic_warm200_h3 online_complete_puzzles 200 3
train_arm atomic_warm200_h4 online_complete_puzzles 200 4

checkpoint_for_arm() {
  local arm="$1"
  if test "$arm" = legacy_flat_h3; then
    printf '%s\n' "$CONTROL_CHECKPOINT"
  else
    printf '%s\n' "$RUN_ROOT/adapt/$arm/step_$TTT_STEPS"
  fi
}

score_eval() {
  local arm="$1"
  local train_h="$2"
  local eval_h="$3"
  local checkpoint="$4"
  local out="$RUN_ROOT/evals/$arm/h$eval_h"
  "$PYTHON_BIN" - "$out" "$SOLUTIONS" "$RUN_ROOT/protocol.json" "$arm" "$train_h" "$eval_h" "$checkpoint" <<'PY_SCORE'
import hashlib
import json
import os
import sys
from pathlib import Path

from kaggle_drm_runner import _find_nested_submission, score_submission

output = Path(sys.argv[1])
solutions = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
submission_path = _find_nested_submission(output)
submission = json.loads(submission_path.read_text(encoding="utf-8"))
score = score_submission(submission, solutions)
score.update({
    "format_version": 1,
    "status": "scored_visible_holdout",
    "selection_is_label_informed": True,
    "arm": sys.argv[4],
    "ttt_h_cycles": int(sys.argv[5]),
    "eval_h_cycles": int(sys.argv[6]),
    "checkpoint": sys.argv[7],
    "checkpoint_sha256": hashlib.sha256(Path(sys.argv[7]).read_bytes()).hexdigest(),
    "submission_path": str(submission_path),
    "protocol_path": sys.argv[3],
})
path = output / "score_report.json"
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(score, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(
    f"{sys.argv[4]} train_h={sys.argv[5]} eval_h={sys.argv[6]} "
    f"attempt1={score['attempt_1_query_hits']}/{score['query_count']} "
    f"top2={score['top_2_query_hits']}/{score['query_count']}"
)
PY_SCORE
}

evaluate_arm() {
  local arm="$1"
  local train_h="$2"
  local eval_h="$3"
  local checkpoint
  checkpoint="$(checkpoint_for_arm "$arm")"
  local out="$RUN_ROOT/evals/$arm/h$eval_h"
  if test -s "$out/score_report.json"; then
    "$PYTHON_BIN" - "$out/score_report.json" "$checkpoint" "$train_h" "$eval_h" <<'PY_REUSE_SCORE'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert report["checkpoint"] == sys.argv[2]
assert report["ttt_h_cycles"] == int(sys.argv[3])
assert report["eval_h_cycles"] == int(sys.argv[4])
assert report["status"] == "scored_visible_holdout"
PY_REUSE_SCORE
    return
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] evaluating arm=$arm train_h=$train_h eval_h=$eval_h"
  "$PYTHON_BIN" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --step "$TTT_STEPS" \
    "global_batch_size=$EVAL_BATCH" \
    "data_paths=[$AIRV_DATA]" \
    "data_paths_test=[$AIRV_DATA]" \
    "eval_seed=$SEED" \
    eval_trajectory_mode=off support_aux_loss=none support_aux_weight=0 \
    "arch.H_cycles=$eval_h"
  score_eval "$arm" "$train_h" "$eval_h" "$checkpoint"
}

for eval_h in 3 4; do
  evaluate_arm legacy_flat_h3 3 "$eval_h"
  evaluate_arm legacy_warm200_h3 3 "$eval_h"
  evaluate_arm atomic_warm200_h3 3 "$eval_h"
  evaluate_arm atomic_warm200_h4 4 "$eval_h"
done

"$PYTHON_BIN" - "$RUN_ROOT" <<'PY_SUMMARY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for report_path in sorted((root / "evals").glob("*/h*/score_report.json")):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows.append({
        key: report[key]
        for key in (
            "arm", "ttt_h_cycles", "eval_h_cycles", "checkpoint",
            "attempt_1_query_hits", "top_2_query_hits",
            "attempt_1_task_hits", "top_2_task_hits", "query_count", "task_count",
        )
    })
if len(rows) != 8:
    raise SystemExit(f"expected eight completed evaluations, found {len(rows)}")
lookup = {(row["arm"], row["eval_h_cycles"]): row for row in rows}

def delta(left, right):
    return {
        key: right[key] - left[key]
        for key in (
            "attempt_1_query_hits", "top_2_query_hits",
            "attempt_1_task_hits", "top_2_task_hits",
        )
    }

comparisons = {
    "inference_h4_minus_h3_by_arm": {
        arm: delta(lookup[(arm, 3)], lookup[(arm, 4)])
        for arm in (
            "legacy_flat_h3", "legacy_warm200_h3",
            "atomic_warm200_h3", "atomic_warm200_h4",
        )
    },
    "warm200_minus_flat_at_ttt_h3": {
        f"eval_h{eval_h}": delta(
            lookup[("legacy_flat_h3", eval_h)],
            lookup[("legacy_warm200_h3", eval_h)],
        )
        for eval_h in (3, 4)
    },
    "atomic_minus_legacy_at_warm200_ttt_h3": {
        f"eval_h{eval_h}": delta(
            lookup[("legacy_warm200_h3", eval_h)],
            lookup[("atomic_warm200_h3", eval_h)],
        )
        for eval_h in (3, 4)
    },
    "ttt_h4_minus_h3_at_atomic_warm200": {
        f"eval_h{eval_h}": delta(
            lookup[("atomic_warm200_h3", eval_h)],
            lookup[("atomic_warm200_h4", eval_h)],
        )
        for eval_h in (3, 4)
    },
}
best = max(
    rows,
    key=lambda row: (
        row["top_2_query_hits"], row["attempt_1_query_hits"],
        row["top_2_task_hits"], row["attempt_1_task_hits"],
        -row["ttt_h_cycles"], -row["eval_h_cycles"], row["arm"],
    ),
)
payload = {
    "format_version": 1,
    "status": "complete",
    "selection_is_label_informed": True,
    "deployability": "diagnostic_only_until_confirmed_on_a_separate_label_free_protocol",
    "protocol_path": str(root / "protocol.json"),
    "rows": rows,
    "controlled_comparisons": comparisons,
    "best_visible_holdout_row": best,
}
path = root / "summary.json"
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, path)
print(json.dumps(payload, indent=2, sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/COMPLETE"
write_queue_status complete
queue_completed=true
echo "[$(date -Is)] W1280 NVARC TTT/inference ablation complete"
