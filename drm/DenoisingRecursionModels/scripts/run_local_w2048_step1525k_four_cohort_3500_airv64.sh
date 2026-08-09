#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic/step_1525000}"
DATA_ROOT="${DRM_HOLDOUT30_ROOT:-/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test}"
CHALLENGES="$DATA_ROOT/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS="$DATA_ROOT/arc-agi-2_evaluation_holdout30_solutions.json"
RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step1525k_four_cohort_3500_airv64_20260808}"

[[ -x "$PY" && -s "$CHECKPOINT" && -s "$CHALLENGES" && -s "$SOLUTIONS" ]]
mkdir -p "$RUN"
exec > >(tee -a "$RUN/run.log") 2>&1

export PYTHONPATH="$ROOT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export DRM_CHECKPOINT_PATH="$CHECKPOINT"
export DRM_CHALLENGES_PATH="$CHALLENGES"
export DRM_OUTPUT_DIR="$RUN/output"
export DRM_SUBMISSION_PATH="$RUN/submission.json"
export DRM_CONFIG_NAME="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"
export DRM_HYDRA_OVERRIDES="augment_train=true augment_dihedral=true augment_color=true augment_translate=true"
export DRM_SUPPORT_AUX="none"

# One local GPU processes four balanced 7-8 task cohorts sequentially. Every
# cohort receives the complete promoted adaptation horizon before its AIRV run.
export DRM_TASK_GROUP_SIZE="8"
export DRM_NUM_GPUS="1"
export DRM_BALANCE_COHORT_COSTS="true"
export DRM_PUBLIC_MAX_TASKS="0"
export DRM_TTT_TASK_EPOCHS_PER_PARENT="3500"
export DRM_TTT_MAX_STEPS="3500"
export DRM_TTT_BUDGET_MODE="per-cohort"
export DRM_TTT_BATCH_SIZE="12"
export DRM_TTT_AUGMENTATION_POOL_PER_PARENT="300"
export DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM="64"
export DRM_EVAL_BATCH_SIZE="32"
export DRM_TTT_SNAPSHOT_EVERY="0"
export DRM_SEED="42"
export DRM_EVAL_SEED="20260803"
export DRM_TTT_EMA_RATE="0.999"
export DRM_LR_WARMUP_FRACTION="0.14285714285714285"
export DRM_OOM_RETRIES="3"
export DRM_COMPILE="false"
export DRM_RESUME="true"
export DRM_DEADLINE_SECONDS="43200"
export DRM_DEADLINE_BUFFER_SECONDS="600"
export DRM_PROGRESS_INTERVAL_SECONDS="60"
unset KAGGLE_IS_COMPETITION_RERUN

cd "$ROOT"
"$PY" -u kaggle_drm_runner.py

"$PY" - "$RUN/submission.json" "$SOLUTIONS" "$RUN/score_report.json" <<'PY'
import json
import sys
from pathlib import Path

submission_path, solutions_path, report_path = map(Path, sys.argv[1:])
submission = json.loads(submission_path.read_text())
solutions = json.loads(solutions_path.read_text())
assert set(submission) == set(solutions)
attempt1_hits = 0
top2_hits = 0
query_count = 0
task_hits = {}
for task_id, expected_rows in solutions.items():
    predicted_rows = submission[task_id]
    assert len(predicted_rows) == len(expected_rows)
    hits = []
    for predicted, expected in zip(predicted_rows, expected_rows, strict=True):
        attempt1 = predicted["attempt_1"] == expected
        top2 = attempt1 or predicted["attempt_2"] == expected
        attempt1_hits += int(attempt1)
        top2_hits += int(top2)
        query_count += 1
        hits.append(top2)
    task_hits[task_id] = hits
solved_tasks = sum(all(hits) for hits in task_hits.values())
report = {
    "task_count": len(task_hits),
    "query_count": query_count,
    "attempt_1_query_hits": attempt1_hits,
    "attempt_1_query_accuracy": attempt1_hits / query_count,
    "top2_query_hits": top2_hits,
    "top2_query_accuracy": top2_hits / query_count,
    "top2_solved_tasks": solved_tasks,
    "top2_task_accuracy": solved_tasks / len(task_hits),
    "task_hits": task_hits,
}
report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps({key: value for key, value in report.items() if key != "task_hits"}, indent=2))
PY

touch "$RUN/COMPLETE"
echo "completed_at=$(date -Is)"
