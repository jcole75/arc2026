#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
BASE="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_holdout30_group_size_pad_20260817}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
HOLDOUT_DIR="${DRM_HOLDOUT30_ROOT:-/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test}"
HOLDOUT_CHALLENGES="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_challenges.json"
HOLDOUT_SOLUTIONS="$HOLDOUT_DIR/arc-agi-2_evaluation_holdout30_solutions.json"
EVAL_CHALLENGES="${DRM_EVAL120_CHALLENGES:-/home/jcole75/arc2026/data/arc-agi-2_evaluation_challenges.json}"
EVAL_SOLUTIONS="${DRM_EVAL120_SOLUTIONS:-/home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json}"
BUILDER="$ROOT/scripts/build_holdout30_padded_group_suites.py"
TOTAL="${DRM_TTT_TOTAL_STEPS:-3500}"
CONFIG_NAME="${DRM_CONFIG_NAME_OVERRIDE:-cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval}"
TTT_BATCH_SIZE="${DRM_TTT_BATCH_SIZE_OVERRIDE:-12}"
EVAL_BATCH_SIZE="${DRM_EVAL_BATCH_SIZE_OVERRIDE:-32}"
HYDRA_OVERRIDES="${DRM_HYDRA_OVERRIDES_OVERRIDE:-augment_train=true augment_dihedral=true augment_color=true augment_translate=true}"
LR_WARMUP_FRACTION="${DRM_LR_WARMUP_FRACTION_OVERRIDE:-0.14285714285714285}"

# label:group_size:extra_count
read -r -a ARMS <<< "${DRM_GROUP_ARMS:-g15:15:0 g20:20:0 g30:30:0 g40:40:10 g120:120:90}"

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE"
test -s "$HOLDOUT_CHALLENGES" && test -s "$HOLDOUT_SOLUTIONS"
test -s "$EVAL_CHALLENGES" && test -s "$EVAL_SOLUTIONS"
mkdir -p "$BASE"
exec 9>"$BASE/launcher.lock"
flock -n 9 || { echo "another group-size pad screen holds $BASE/launcher.lock"; exit 0; }
exec > >(tee -a "$BASE/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

holdout_ids="$("$PY" - "$HOLDOUT_CHALLENGES" <<'PY'
import json, sys
print(",".join(json.load(open(sys.argv[1]))))
PY
)"

echo "[$(date -Is)] W1280 holdout30 group-size pad screen"
echo "source=$SOURCE"
echo "base=$BASE"
echo "holdout_ids=$holdout_ids"
echo "arms=${ARMS[*]}"

while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -Eq '^[[:space:]]*[0-9]+'; do
  echo "[$(date -Is)] waiting for local CUDA compute process"
  sleep 30
done

for spec in "${ARMS[@]}"; do
  IFS=':' read -r label group extra <<< "$spec"
  run="$BASE/$label"
  mkdir -p "$run"
  if test -f "$run/COMPLETE"; then
    echo "[$(date -Is)] skip $label, already COMPLETE"
    continue
  fi
  "$PY" "$BUILDER" \
    --holdout-challenges "$HOLDOUT_CHALLENGES" \
    --holdout-solutions "$HOLDOUT_SOLUTIONS" \
    --eval-challenges "$EVAL_CHALLENGES" \
    --eval-solutions "$EVAL_SOLUTIONS" \
    --output-dir "$BASE/suites" \
    --extra-count "$extra" \
    --label "$label"
  challenges="$BASE/suites/$label/challenges.json"
  solutions="$BASE/suites/$label/solutions.json"
  task_count="$("$PY" - "$challenges" <<'PY'
import json, sys
print(len(json.load(open(sys.argv[1]))))
PY
)"
  cohort_count=$(( (task_count + group - 1) / group ))
  cap=$(( (TOTAL + cohort_count - 1) / cohort_count ))
  echo "[$(date -Is)] starting $label group=$group extras=$extra tasks=$task_count cohorts=$cohort_count cap=$cap"
  export DRM_CHECKPOINT_PATH="$SOURCE"
  export DRM_CHALLENGES_PATH="$challenges"
  export DRM_SOLUTIONS_PATH="$solutions"
  export DRM_OUTPUT_DIR="$run/output"
  export DRM_SUBMISSION_PATH="$run/submission.json"
  export DRM_SCORE_REPORT_PATH="$run/score_report.json"
  export DRM_CONFIG_NAME="$CONFIG_NAME"
  export DRM_HYDRA_OVERRIDES="$HYDRA_OVERRIDES"
  export DRM_TASK_GROUP_SIZE="$group"
  export DRM_MAX_GROUP_SIZE="$group"
  export DRM_NUM_GPUS=1
  export DRM_BALANCE_COHORT_COSTS=true
  export DRM_PUBLIC_MAX_TASKS=0
  export DRM_AIRV_TASK_IDS="$holdout_ids"
  export DRM_TTT_TASK_EPOCHS_PER_PARENT=3500
  export DRM_TTT_MAX_STEPS="$cap"
  export DRM_TTT_BUDGET_MODE=per-cohort
  export DRM_TTT_BATCH_SIZE="$TTT_BATCH_SIZE"
  export DRM_TTT_AUGMENTATION_POOL_PER_PARENT=0
  export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=8
  export DRM_EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
  export DRM_TTT_SNAPSHOT_EVERY=0
  export DRM_SEED=20260817
  export DRM_EVAL_SEED=20260817
  export DRM_TTT_EMA_RATE=0.999
  export DRM_LR_WARMUP_FRACTION="$LR_WARMUP_FRACTION"
  export DRM_OOM_RETRIES=3
  export DRM_COMPILE=false
  export DRM_RESUME=true
  export DRM_DEADLINE_SECONDS=0
  export DRM_DEADLINE_BUFFER_SECONDS=0
  export DRM_PROGRESS_INTERVAL_SECONDS=60
  unset KAGGLE_IS_COMPETITION_RERUN
  "$PY" -u kaggle_drm_runner.py
  "$PY" "$BUILDER" \
    --holdout-challenges "$HOLDOUT_CHALLENGES" \
    --holdout-solutions "$HOLDOUT_SOLUTIONS" \
    --eval-challenges "$EVAL_CHALLENGES" \
    --eval-solutions "$EVAL_SOLUTIONS" \
    --output-dir "$BASE/suites" \
    --extra-count "$extra" \
    --label "$label" \
    --score-submission "$run/submission.json" \
    --score-output "$run/holdout_score_report.json"
  touch "$run/COMPLETE"
done

"$PY" - "$BASE" <<'PY'
import json
from pathlib import Path
import sys
base = Path(sys.argv[1])
rows = []
for path in sorted(base.glob("*/holdout_score_report.json")):
    report = json.loads(path.read_text())
    rows.append({
        "arm": path.parent.name,
        "attempt_1_query_hits": report["attempt_1_query_hits"],
        "top_2_query_hits": report["top_2_query_hits"],
        "query_count": report["query_count"],
        "attempt_1_task_hits": report["attempt_1_task_hits"],
        "top_2_task_hits": report["top_2_task_hits"],
        "task_count": report["task_count"],
        "attempt_1_query_accuracy": report["attempt_1_query_accuracy"],
        "top_2_query_accuracy": report["top_2_query_accuracy"],
        "attempt_1_task_accuracy": report["attempt_1_task_accuracy"],
        "top_2_task_accuracy": report["top_2_task_accuracy"],
    })
summary = {"arms": rows}
(base / "holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

touch "$BASE/COMPLETE"
echo "[$(date -Is)] group-size pad screen complete"
