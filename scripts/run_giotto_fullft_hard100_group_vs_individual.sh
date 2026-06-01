#!/usr/bin/env bash
set -u

cd /home/jcole75/arc2026 || exit 1
source .venv/bin/activate

RUN_ID="${1:-giotto_fullft_hard100_group_vs_individual_$(date +%Y%m%d_%H%M%S)}"
GROUP_PREFIX="${RUN_ID}_group_all"
INDIV_PREFIX="${RUN_ID}_individual"

export PYTHONPATH=/home/jcole75/arc2026
export ARC_SKIP_GIT_CHANGES_ARCHIVE=1
export TEST_MODE=1
export TEST_MODE_NUM_TASKS=100
export TEST_MODE_TASK_IDS=
export TEST_MODE_SAMPLE_SEED=42
export DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json
export ARC_DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json
export MODEL_PATHS=/media/jcole75/Acer/arc2026-models/giotto/arc-model
export GIOTTO_LONGT5_MODEL_PATH=/media/jcole75/Acer/arc2026-models/giotto/arc-model
export TOTAL_TIME_HOURS="${TOTAL_TIME_HOURS:-12}"
export BUFFER_TIME_MINUTES="${BUFFER_TIME_MINUTES:-20}"
export GIOTTO_DEADLINE_GUARD_SECONDS="${GIOTTO_DEADLINE_GUARD_SECONDS:-120}"
export GIOTTO_SUBPROCESS_RESERVE_SECONDS="${GIOTTO_SUBPROCESS_RESERVE_SECONDS:-60}"

echo "run_id=${RUN_ID}"
echo "group_report_prefix=${GROUP_PREFIX}"
echo "individual_report_prefix=${INDIV_PREFIX}"
echo "data_path=${DATA_PATH}"

export MODEL_CONFIG_MODULES=src.modules.config.model_configs.giotto_longt5_fullft_group_all_support1
echo "[RUN] hard100 full FT group-all support1"
python -m src.main_implicit_grid_search \
  --report-prefix "${GROUP_PREFIX}" \
  --title "Giotto full FT group-all support1 hard100" \
  --run-title "giotto_fullft_group_all_support1_hard100"
STATUS_GROUP=$?
echo "[DONE] group-all status=${STATUS_GROUP}"

export MODEL_CONFIG_MODULES=src.modules.config.model_configs.giotto_longt5_fullft_best_support1
echo "[RUN] hard100 full FT individual support1"
python -m src.main_implicit_grid_search \
  --report-prefix "${INDIV_PREFIX}" \
  --title "Giotto full FT individual support1 hard100" \
  --run-title "giotto_fullft_individual_support1_hard100"
STATUS_INDIV=$?
echo "[DONE] individual status=${STATUS_INDIV}"

if [[ "${STATUS_GROUP}" -ne 0 ]]; then
  exit "${STATUS_GROUP}"
fi
exit "${STATUS_INDIV}"
