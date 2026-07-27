#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
BASE="$ROOT/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned"
DATA="${EXPERIMENT_DATA:-$ROOT/data/arc-agi-1-5_eval_set_100_hard_challenges.json}"
SOLUTIONS="${EXPERIMENT_SOLUTIONS:-$ROOT/data/arc-agi-1-5_eval_set_100_hard_solutions.json}"
RUN_ID="${RUN_ID:-codet5_small_asymmetric_ttt500_rl50_20260725}"
OUT="$ROOT/work/$RUN_ID"
EVAL_SEED="${EVAL_SEED:-616161}"
FOUNDATION_SEED="${FOUNDATION_SEED:-525001}"
BRANCH_SEED="${BRANCH_SEED:-525002}"
POST_SEED="${POST_SEED:-525003}"
FOCUSED_RL100_ONLY="${FOCUSED_RL100_ONLY:-0}"
TEST_TASKS="${TEST_TASKS:-100}"
EVAL_GROUP_SIZE="${EVAL_GROUP_SIZE:-$TEST_TASKS}"
mkdir -p "$OUT/evals" "$ROOT/test_reports" "$ROOT/run_logs"
cd "$ROOT"
[[ -f .env ]] && { set -a; source .env; set +a; }
[[ -s "$BASE/model.safetensors" && -s "$DATA" && -s "$SOLUTIONS" ]]

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "base=$(realpath "$BASE")"
  echo "challenges=$(realpath "$DATA")"
  echo "solutions=$(realpath "$SOLUTIONS")"
  echo "schedule=TTT500 -> RL50 -> branch final TTT0/10/25"
  echo "controls=pure TTT550/560/575 from the exact TTT500 parent"
  echo "extension=fresh TTT500 -> RL100 versus pure TTT600"
  echo "inference_seed=$EVAL_SEED"
  echo "foundation_seed=$FOUNDATION_SEED"
  echo "branch_seed=$BRANCH_SEED"
  echo "focused_rl100_only=$FOCUSED_RL100_ONLY"
  echo "test_tasks=$TEST_TASKS"
  echo "eval_group_size=$EVAL_GROUP_SIZE"
} | tee "$OUT/manifest.txt"

sft() {
  local name="$1" parent="$2" steps="$3" seed="$4" dir="$OUT/$1"
  [[ -s "$dir/step_$steps/model.safetensors" ]] && { echo "$name already complete"; return; }
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "$PY" -u scripts/train_codet5_postttt_rl.py --mode sft \
      --model-path "$parent" --challenge-path "$DATA" --output-dir "$dir" \
      --steps "$steps" --milestones "$steps" --seed "$seed" --learning-rate 1e-6 \
      --rollout-preflight-steps 10 --wandb-project "" 2>&1 | tee "$OUT/$name.log"
}

rl() {
  local name="$1" parent="$2" steps="$3" seed="$4" dir="$OUT/$1"
  [[ -s "$dir/step_$steps/model.safetensors" ]] && { echo "$name already complete"; return; }
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "$PY" -u scripts/train_codet5_postttt_rl.py --mode grpo \
      --credit-assignment cell --augmentation-views 4 --group-size 8 --temperature 0.5 --top-p 0.95 \
      --learning-rate 1e-6 --kl-coef 0.01 --sft-coef 0.25 --global-advantage-coef 1.0 \
      --cell-advantage-coef 1.0 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --generalization-advantage-coef 1.0 \
      --policy-microbatch-size 4 --rollout-preflight-steps 10 \
      --rollout-min-mapped-step-fraction 0.8 --rollout-min-dimension-step-fraction 0.8 \
      --rollout-min-active-policy-step-fraction 0.5 --model-path "$parent" \
      --challenge-path "$DATA" --output-dir "$dir" --steps "$steps" --milestones "$steps" \
      --seed "$seed" --wandb-project "" 2>&1 | tee "$OUT/$name.log"
}

sft foundation_ttt500 "$BASE" 500 "$FOUNDATION_SEED"
FOUNDATION="$OUT/foundation_ttt500/step_500"
if [[ "$FOCUSED_RL100_ONLY" != 1 ]]; then
  rl rl50 "$FOUNDATION" 50 "$BRANCH_SEED"
  RL50="$OUT/rl50/step_50"
  sft rl50_ttt10 "$RL50" 10 "$POST_SEED"
  sft rl50_ttt25 "$RL50" 25 "$POST_SEED"
  sft control_ttt550 "$FOUNDATION" 50 "$BRANCH_SEED"
  CONTROL550="$OUT/control_ttt550/step_50"
  sft control_ttt560 "$CONTROL550" 10 "$POST_SEED"
  sft control_ttt575 "$CONTROL550" 25 "$POST_SEED"
fi
rl rl100 "$FOUNDATION" 100 "$BRANCH_SEED"
sft control_ttt600 "$FOUNDATION" 100 "$BRANCH_SEED"

evaluate() {
  local label="$1" checkpoint="$2" marker="$OUT/evals/$1.complete"
  [[ -s "$checkpoint/model.safetensors" ]]
  [[ -s "$marker" ]] && { echo "$label evaluation already complete"; return; }
  local prefix="${RUN_ID}_${label}_airv1000_seed${EVAL_SEED}"
  env PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$ROOT" \
    MODEL_CONFIG_MODULES=src.modules.config.model_configs.codet5_small_airv_decode_only \
    ARC_DATA_PATH="$DATA" DATA_PATH="$DATA" SOLUTIONS_PATH="$SOLUTIONS" ARC_INFERENCE_SEED="$EVAL_SEED" \
    PYTHONHASHSEED="$EVAL_SEED" TEST_MODE=1 DETECT_TEST_MODE_ID=false ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED=515151 TEST_MODE_NUM_TASKS="$TEST_TASKS" TOTAL_TIME_MINUTES=720 BUFFER_TIME_MINUTES=10 \
    SE=1 GROUP_SIZE="$EVAL_GROUP_SIZE" GLOBAL_TTT_ENABLED=false TEST_MODE_TTT_ITEMS=0 TEST_MODE_INFERENCE_ITEMS=1000 \
    CODET5_AIRV_DECODE_INFERENCE_ITEMS=1000 CODET5_SMALL_MODEL_PATH="$checkpoint" \
    PRESERVE_FINETUNED_MODEL=true CODET5_EVAL_BATCH_SIZE=16 CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    CODET5_LBR_ENABLED=0 CODET5_GENERATION_MODE=standard CODET5_LEGACY_METADATA_ENABLED=false \
    CODET5_GRID_FEATURES_ENABLED=false CODET5_DIFFERENCE_MAP_ENABLED=false \
    CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false CODET5_SYMBOLIC_FILTERS_ENABLED=false \
    SIDECARRANK_AIRV_ENABLED=false "$PY" -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$prefix" --title "Asymmetric TTT500/RL50: $label" --run-title "${RUN_ID}_${label}"
  "$PY" - "$ROOT" "$marker" "$prefix" <<'PY'
import json, sys
from pathlib import Path
root, marker, prefix = sys.argv[1:]
reports = sorted(Path(root, "test_reports").glob(f"{prefix}*.json"), key=lambda p:p.stat().st_mtime, reverse=True)
if not reports: raise SystemExit(f"missing report for {prefix}")
Path(marker).write_text(json.dumps({"report":str(reports[0])}, indent=2)+"\n")
PY
}

evaluate foundation_ttt500 "$FOUNDATION"
if [[ "$FOCUSED_RL100_ONLY" != 1 ]]; then
  evaluate rl50 "$RL50"
  evaluate rl50_ttt10 "$OUT/rl50_ttt10/step_10"
  evaluate rl50_ttt25 "$OUT/rl50_ttt25/step_25"
  evaluate control_ttt550 "$CONTROL550"
  evaluate control_ttt560 "$OUT/control_ttt560/step_10"
  evaluate control_ttt575 "$OUT/control_ttt575/step_25"
fi
evaluate rl100 "$OUT/rl100/step_100"
evaluate control_ttt600 "$OUT/control_ttt600/step_100"

"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for marker in sorted((root/'evals').glob('*.complete')):
    report=Path(json.loads(marker.read_text())['report']); score=json.loads(report.read_text())['combinations'][0]['score']; total=int(score.get('total_tasks') or 100)
    row={'label':marker.stem,'attempted':score.get('attempted_tasks'),'total':total,
         'top1_solved':int(score.get('top1_solved_tasks') or 0),'top2_solved':int(score.get('top2_solved_tasks') or 0),
         'topmax_solved':int(score.get('top_max_solved_tasks') or 0),'pixel_acc_top1':score.get('pixel_acc_top1'),
         'pixel_acc_top2':score.get('pixel_acc_top2'),'report':str(report)}; rows.append(row)
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print('label\ttop1\ttop2\ttopmax\tpixel1\tpixel2')
for r in rows: print(f"{r['label']}\t{r['top1_solved']}/{r['total']}\t{r['top2_solved']}/{r['total']}\t{r['topmax_solved']}/{r['total']}\t{r['pixel_acc_top1']}\t{r['pixel_acc_top2']}")
PY
