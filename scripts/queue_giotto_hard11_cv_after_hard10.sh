#!/usr/bin/env bash
set -euo pipefail

cd /home/jcole75/arc2026

WAIT_SESSION="${WAIT_SESSION:-giotto_hard10_recipe_grid_20260524_075624}"
SOURCE_REPORT="${SOURCE_REPORT:-test_reports/giotto_hard10_recipe_grid_20260524_075624.json}"
TOP_K="${TOP_K:-3}"
TASK_IDS_HARD11="${TASK_IDS_HARD11:-task_8,task_15,task_17,task_27,task_28,task_32,task_35,task_37,task_38,task_41,task_49}"

echo "Waiting for tmux session ${WAIT_SESSION} to finish..."
while tmux has-session -t "${WAIT_SESSION}" 2>/dev/null; do
  sleep 300
done

if [[ ! -f "${SOURCE_REPORT}" ]]; then
  echo "Missing source report: ${SOURCE_REPORT}" >&2
  exit 1
fi

INDICES="$(
  TOP_K="${TOP_K}" SOURCE_REPORT="${SOURCE_REPORT}" .venv/bin/python3 - <<'PY'
import json
import os

top_k = int(os.environ.get("TOP_K", "3"))
source = os.environ["SOURCE_REPORT"]
with open(source) as f:
    data = json.load(f)

rows = []
for row in data.get("combinations", []):
    if row.get("status") != "success":
        continue
    score = row.get("score") or {}
    cid = int(row.get("base_combination_id", row.get("combination_id", -1)))
    rows.append(
        (
            score.get("top2_solved_tasks", score.get("top2_score", 0)),
            score.get("top_max_solved_tasks", score.get("top_max_score", 0)),
            score.get("pixel_acc_top2", 0.0),
            -float(row.get("duration_sec", 0.0) or 0.0),
            cid,
        )
    )

rows.sort(reverse=True)
selected = []
for *_metrics, cid in rows:
    if cid not in selected:
        selected.append(cid)
    if len(selected) >= top_k:
        break

if not selected:
    raise SystemExit("No successful rows found in source report")
print(",".join(str(cid) for cid in selected))
PY
)"

echo "Selected hard11 CV combination ids from ${SOURCE_REPORT}: ${INDICES}"
echo "Hard11 task ids: ${TASK_IDS_HARD11}"

source .venv/bin/activate
env \
  PYTHONUNBUFFERED=1 \
  PYTHONPATH=. \
  MODEL_CONFIG_MODULES=giotto_longt5_recipe_grid_hard10 \
  TEST_MODE=1 \
  TEST_MODE_TASK_IDS="${TASK_IDS_HARD11}" \
  TEST_MODE_NUM_TASKS=11 \
  TEST_MODE_SAMPLE_SEED=42 \
  ARC_DATA_PATH=/home/jcole75/arc2026/data/arc-agi-1-5_eval_set_100_hard_challenges.json \
  TOTAL_TIME_HOURS=48 \
  GIOTTO_MAX_INPUT_LENGTH=10000 \
  GIOTTO_MAX_TARGET_LENGTH=1000 \
  GIOTTO_MAX_GENERATION_LENGTH=1000 \
  GIOTTO_USE_BF16=true \
  GIOTTO_USE_FP16=false \
  GIOTTO_USE_GRADIENT_CHECKPOINTING=true \
  GIOTTO_TRAIN_BATCH_SIZE=1 \
  GIOTTO_EVAL_BATCH_SIZE=1 \
  GIOTTO_GENERATION_NUM_VIEWS=4 \
  GIOTTO_GENERATION_BEAM_SIZE=3 \
  GIOTTO_RETURN_TOP_K=2 \
  GIOTTO_TTT_USE_ALL_D4=true \
  GIOTTO_TTT_MAX_ITEMS=0 \
  GIOTTO_SCORING_USE_D4=true \
  GIOTTO_SCORING_TRAVERSALS=row_by_row \
  GIOTTO_SCORING_CANDIDATE_LIMIT=4 \
  GIOTTO_FILTERING_FALLBACK_ENABLED=false \
  GIOTTO_ADAPTIVE_ENABLED=false \
  .venv/bin/python3 -m src.main_implicit_grid_search \
    --report-prefix giotto_hard11_top3_cv \
    --title "Giotto hard11 top3 recipe CV" \
    --run-title "giotto_hard11_top3_cv_combo{combo_id}" \
    --combination-indices "${INDICES}"
