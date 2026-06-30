#!/usr/bin/env bash
set -euo pipefail

# Larger-pool cross-validation wrapper around the Giotto submission tuning script.
# Defaults to 10 parent tasks / 17 test outputs from ARC-AGI-2 holdout30:
# - 7666fa5d, 7b0280bc: frequently solved diagnostic positives
# - b6f77b65, 78332cb0: mixed/multi-output diagnostic tasks
# - 16b78196, 16de56c4, 221dfab4, 247ef758: prior 4-task Kaggle smoke set
# - 36a08778, 53fb4810: extra holdout parents for broader coverage

ROOT_DIR="${ROOT_DIR:-/home/jcole75/arc2026}"
STAMP="${T5GEMMA2_GIOTTO_TUNE_STAMP:-cv10_$(date +%Y%m%d_%H%M%S)}"

export DIAGNOSTIC_TASK_IDS="${GIOTTO_CV_TASK_IDS:-7666fa5d,7b0280bc,b6f77b65,78332cb0,16b78196,16de56c4,221dfab4,247ef758,36a08778,53fb4810}"
export DIAGNOSTIC_NUM_TASKS="${GIOTTO_CV_NUM_TASKS:-10}"
export RUN_CASES="${GIOTTO_CV_RUN_CASES:-baseline_current,ttt192_scoring_identity,baseline_self2_current}"
export T5GEMMA2_GIOTTO_TUNE_STAMP="$STAMP"

echo "[$(date -Is)] Giotto cross-validation pool"
echo "tasks=$DIAGNOSTIC_TASK_IDS"
echo "num_tasks=$DIAGNOSTIC_NUM_TASKS"
echo "run_cases=$RUN_CASES"
echo "stamp=$T5GEMMA2_GIOTTO_TUNE_STAMP"

exec "$ROOT_DIR/scripts/run_t5gemma2_giotto_submission_tune_5items.sh"
