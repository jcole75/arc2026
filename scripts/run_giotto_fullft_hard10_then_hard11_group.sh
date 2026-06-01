#!/usr/bin/env bash
set -u

cd /home/jcole75/arc2026 || exit 1
source .venv/bin/activate

RUN_ID="${1:-giotto_fullft_hard10_then_hard11_group_$(date +%Y%m%d_%H%M%S)}"
HARD10_PREFIX="${RUN_ID}_hard10"
HARD11_PREFIX="${RUN_ID}_hard11_group_all"

export PYTHONPATH=/home/jcole75/arc2026
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export TEST_MODE=1
export DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json
export MODEL_PATHS=/media/jcole75/Acer/arc2026-models/giotto/arc-model
export GIOTTO_LONGT5_MODEL_PATH=/media/jcole75/Acer/arc2026-models/giotto/arc-model

echo "run_id=${RUN_ID}"
echo "hard10_report_prefix=${HARD10_PREFIX}"
echo "hard11_report_prefix=${HARD11_PREFIX}"

export TEST_MODE_TASK_IDS=task_11,task_20,task_21,task_24,task_34,task_37,task_40,task_82,task_87,task_94
export MODEL_CONFIG_MODULES=src.modules.config.model_configs.giotto_longt5_fullft_best_support1
echo "[RUN] hard10 full FT best support1"
python -m src.main_implicit_grid_search \
  --report-prefix "${HARD10_PREFIX}" \
  --title "Giotto full FT best support1 hard10" \
  --run-title "giotto_fullft_best_support1_hard10"
STATUS10=$?
echo "[DONE] hard10 status=${STATUS10}"

export TEST_MODE_TASK_IDS=task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49
export MODEL_CONFIG_MODULES=src.modules.config.model_configs.giotto_longt5_fullft_group_all_support1
echo "[RUN] hard11 full FT group-all support1"
python -m src.main_implicit_grid_search \
  --report-prefix "${HARD11_PREFIX}" \
  --title "Giotto full FT group-all support1 hard11" \
  --run-title "giotto_fullft_group_all_support1_hard11"
STATUS11=$?
echo "[DONE] hard11 status=${STATUS11}"

exit "${STATUS11}"
