#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
SOURCE_MODEL="$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned"
CHALLENGES="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
SOLUTIONS="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json"
LONG_TTT_ROOT="$ROOT_DIR/work/codet5_small_alternating_10k_20260725/stage1_ttt"
RUN_ID="codet5_small_alternating_paired_repaired_20260725"
RUN_ROOT="$ROOT_DIR/work/$RUN_ID"
TASK_SEED=515151
INFERENCE_SEED=616161
STEPS=100
INFERENCE_ITEMS=1000

mkdir -p "$RUN_ROOT/evals" "$ROOT_DIR/test_reports" "$ROOT_DIR/run_logs"
cd "$ROOT_DIR"
[[ -f .env ]] && { set -a; source .env; set +a; }
[[ -s "$SOURCE_MODEL/model.safetensors" ]]
[[ -s "$CHALLENGES" && -s "$SOLUTIONS" ]]

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "source_model=$(realpath "$SOURCE_MODEL")"
  echo "challenges=$(realpath "$CHALLENGES")"
  echo "solutions=$(realpath "$SOLUTIONS")"
  echo "task_seed=$TASK_SEED"
  echo "inference_seed=$INFERENCE_SEED"
  echo "design=shared exact TTT100 parent; phase-specific training seeds; alternate ends in TTT"
  echo "alternate=TTT100(shared)->RL100->TTT100->RL100->TTT100"
  echo "control=TTT100(shared)->TTT100->TTT100->TTT100->TTT100"
  echo "external_controls=continuous TTT5000 and TTT10000 from stopped long experiment"
} | tee "$RUN_ROOT/manifest.txt"

train_sft() {
  local label="$1" parent="$2" seed="$3" out="$RUN_ROOT/$1"
  [[ -s "$out/step_$STEPS/model.safetensors" ]] && { echo "$label already complete"; return; }
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
      --mode sft --model-path "$parent" --challenge-path "$CHALLENGES" \
      --output-dir "$out" --seed "$seed" --steps "$STEPS" --milestones "$STEPS" \
      --rollout-preflight-steps 10 --learning-rate 1e-6 --wandb-project "" \
      2>&1 | tee "$RUN_ROOT/$label.log"
}

train_rl() {
  local label="$1" parent="$2" seed="$3" out="$RUN_ROOT/$1"
  [[ -s "$out/step_$STEPS/model.safetensors" ]] && { echo "$label already complete"; return; }
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
      --mode grpo --credit-assignment cell --augmentation-views 4 --group-size 8 \
      --temperature 0.5 --top-p 0.95 --learning-rate 1e-6 --kl-coef 0.01 \
      --sft-coef 0.25 --global-advantage-coef 1.0 --cell-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 --policy-microbatch-size 4 \
      --rollout-preflight-steps 10 --rollout-min-mapped-step-fraction 0.8 \
      --rollout-min-dimension-step-fraction 0.8 --rollout-min-active-policy-step-fraction 0.5 \
      --model-path "$parent" --challenge-path "$CHALLENGES" --output-dir "$out" \
      --steps "$STEPS" --milestones "$STEPS" --seed "$seed" --wandb-project "" \
      2>&1 | tee "$RUN_ROOT/$label.log"
}

SHARED="$RUN_ROOT/shared_ttt100/step_$STEPS"
train_sft shared_ttt100 "$SOURCE_MODEL" 515151
train_rl alt_rl1 "$SHARED" 515152
train_sft alt_ttt2 "$RUN_ROOT/alt_rl1/step_$STEPS" 515153
train_rl alt_rl2 "$RUN_ROOT/alt_ttt2/step_$STEPS" 515154
train_sft alt_ttt3 "$RUN_ROOT/alt_rl2/step_$STEPS" 515155
train_sft ctrl_ttt200 "$SHARED" 515152
train_sft ctrl_ttt300 "$RUN_ROOT/ctrl_ttt200/step_$STEPS" 515153
train_sft ctrl_ttt400 "$RUN_ROOT/ctrl_ttt300/step_$STEPS" 515154
train_sft ctrl_ttt500 "$RUN_ROOT/ctrl_ttt400/step_$STEPS" 515155

evaluate() {
  local label="$1" checkpoint="$2" marker="$RUN_ROOT/evals/$1.complete"
  [[ -s "$checkpoint/model.safetensors" ]]
  [[ -s "$marker" ]] && { echo "$label evaluation already complete"; return; }
  local prefix="${RUN_ID}_${label}_airv${INFERENCE_ITEMS}_seed${INFERENCE_SEED}"
  env PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$ROOT_DIR" \
    MODEL_CONFIG_MODULES=src.modules.config.model_configs.codet5_small_airv_decode_only \
    ARC_DATA_PATH="$CHALLENGES" DATA_PATH="$CHALLENGES" ARC_INFERENCE_SEED="$INFERENCE_SEED" \
    PYTHONHASHSEED="$INFERENCE_SEED" TEST_MODE=1 ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED="$TASK_SEED" TEST_MODE_NUM_TASKS=100 TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 SE=1 GROUP_SIZE=100 GLOBAL_TTT_ENABLED=false TEST_MODE_TTT_ITEMS=0 \
    TEST_MODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" CODET5_AIRV_DECODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" \
    CODET5_SMALL_MODEL_PATH="$checkpoint" PRESERVE_FINETUNED_MODEL=true CODET5_EVAL_BATCH_SIZE=16 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 CODET5_LBR_ENABLED=0 CODET5_GENERATION_MODE=standard \
    CODET5_LEGACY_METADATA_ENABLED=false CODET5_GRID_FEATURES_ENABLED=false \
    CODET5_DIFFERENCE_MAP_ENABLED=false CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
    CODET5_SYMBOLIC_FILTERS_ENABLED=false SIDECARRANK_AIRV_ENABLED=false \
    "$PYTHON_BIN" -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$prefix" --title "Paired alternating TTT-RL: $label" --run-title "${RUN_ID}_${label}"
  "$PYTHON_BIN" - "$ROOT_DIR" "$marker" "$prefix" <<'PY'
import json, sys
from pathlib import Path
root, marker, prefix = sys.argv[1:]
reports = sorted(Path(root, "test_reports").glob(f"{prefix}*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if not reports: raise SystemExit(f"missing report for {prefix}")
Path(marker).write_text(json.dumps({"report": str(reports[0])}, indent=2) + "\n")
PY
}

evaluate shared_ttt100 "$SHARED"
evaluate alt_rl1 "$RUN_ROOT/alt_rl1/step_$STEPS"
evaluate alt_ttt2 "$RUN_ROOT/alt_ttt2/step_$STEPS"
evaluate alt_rl2 "$RUN_ROOT/alt_rl2/step_$STEPS"
evaluate alt_ttt3 "$RUN_ROOT/alt_ttt3/step_$STEPS"
evaluate ctrl_ttt200 "$RUN_ROOT/ctrl_ttt200/step_$STEPS"
evaluate ctrl_ttt300 "$RUN_ROOT/ctrl_ttt300/step_$STEPS"
evaluate ctrl_ttt400 "$RUN_ROOT/ctrl_ttt400/step_$STEPS"
evaluate ctrl_ttt500 "$RUN_ROOT/ctrl_ttt500/step_$STEPS"
evaluate continuous_ttt5000 "$LONG_TTT_ROOT/step_5000"
evaluate continuous_ttt10000 "$LONG_TTT_ROOT/step_10000"

"$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); rows = []
for marker in sorted((root / "evals").glob("*.complete")):
    report_path = Path(json.loads(marker.read_text())["report"])
    combo = json.loads(report_path.read_text())["combinations"][0]
    score = combo["score"] or {}; total = int(score.get("total_tasks") or 100)
    row = {"label": marker.stem, "total_tasks": total, "attempted_tasks": score.get("attempted_tasks"),
           "top1_solved": int(score.get("top1_solved_tasks") or 0),
           "top2_solved": int(score.get("top2_solved_tasks") or 0),
           "topmax_solved": int(score.get("top_max_solved_tasks") or 0),
           "pixel_acc_top1": score.get("pixel_acc_top1"), "pixel_acc_top2": score.get("pixel_acc_top2"),
           "report": str(report_path)}
    row.update({k: row[f"{k}_solved"] / total for k in ("top1", "top2", "topmax")}); rows.append(row)
(root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
print("label\tattempted\ttop1\ttop2\ttopmax\tpixel1\tpixel2")
for r in rows: print(f"{r['label']}\t{r['attempted_tasks']}/{r['total_tasks']}\t{r['top1_solved']}/{r['total_tasks']}\t{r['top2_solved']}/{r['total_tasks']}\t{r['topmax_solved']}/{r['total_tasks']}\t{r['pixel_acc_top1']}\t{r['pixel_acc_top2']}")
PY
