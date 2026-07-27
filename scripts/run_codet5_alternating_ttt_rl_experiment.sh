#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
SOURCE_MODEL="$ROOT_DIR/work/codet5_small_airv_vs_giotto_decode_20260531_125643/model_fine_tuned"
CHALLENGES="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_challenges.json"
SOLUTIONS="$ROOT_DIR/data/arc-agi-1-5_eval_set_100_hard_solutions.json"
RUN_ID="codet5_small_alternating_ttt_rl_20260725"
RUN_ROOT="$ROOT_DIR/work/$RUN_ID"
SEED="515151"
STEPS="100"
INFERENCE_ITEMS="1000"

mkdir -p "$RUN_ROOT/evals" "$ROOT_DIR/run_logs" "$ROOT_DIR/test_reports"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
fi

echo "=========================================================================="
echo "Starting Alternating TTT <-> RL CodeT5 Experiment"
echo "Run ID: $RUN_ID"
echo "Root: $RUN_ROOT"
echo "Base Checkpoint: $SOURCE_MODEL"
echo "Steps per phase: $STEPS"
echo "=========================================================================="

{
  echo "run_id=$RUN_ID"
  echo "started_at=$(date -Is)"
  echo "host=$(hostname)"
  echo "source_model=$(realpath "$SOURCE_MODEL")"
  echo "challenges=$(realpath "$CHALLENGES")"
  echo "solutions=$(realpath "$SOLUTIONS")"
  echo "seed=$SEED"
  echo "steps_per_phase=$STEPS"
  echo "inference_items=$INFERENCE_ITEMS"
  echo "sequence=Base -> TTT-1 -> RL-1 -> TTT-2 -> RL-2 -> AIRV"
} | tee "$RUN_ROOT/manifest.txt"

# Stage 1: TTT-1 (SFT on support set)
STAGE1_DIR="$RUN_ROOT/stage1_ttt"
if [[ ! -s "$STAGE1_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 1: TTT-1 (SFT 100 steps from Base)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$SOURCE_MODEL" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE1_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage1_ttt.log"
else
  echo "[$(date -Is)] Stage 1: TTT-1 already complete."
fi

# Stage 2: RL-1 (4-view GRPO from Stage 1)
STAGE2_DIR="$RUN_ROOT/stage2_rl"
if [[ ! -s "$STAGE2_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 2: RL-1 (4-view GRPO 100 steps from Stage 1 TTT-1)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views 4 \
    --group-size 8 \
    --temperature 0.5 \
    --top-p 0.95 \
    --learning-rate 1e-6 \
    --kl-coef 0.01 \
    --sft-coef 0.25 \
    --global-advantage-coef 1.0 \
    --cell-advantage-coef 1.0 \
    --generalization-minimum-weight 0.5 \
    --generalization-consistency-weight 0.25 \
    --generalization-advantage-coef 1.0 \
    --policy-microbatch-size 4 \
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.0 \
    --rollout-min-dimension-step-fraction 0.0 \
    --rollout-min-active-policy-step-fraction 0.0 \
    --model-path "$STAGE1_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE2_DIR" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --seed "$SEED" \
    2>&1 | tee "$RUN_ROOT/stage2_rl.log"
else
  echo "[$(date -Is)] Stage 2: RL-1 already complete."
fi

# Stage 3: TTT-2 (SFT on support set from Stage 2)
STAGE3_DIR="$RUN_ROOT/stage3_ttt"
if [[ ! -s "$STAGE3_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 3: TTT-2 (SFT 100 steps from Stage 2 RL-1)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode sft \
    --model-path "$STAGE2_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE3_DIR" \
    --seed "$SEED" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --rollout-preflight-steps 10 \
    --learning-rate 1e-6 \
    2>&1 | tee "$RUN_ROOT/stage3_ttt.log"
else
  echo "[$(date -Is)] Stage 3: TTT-2 already complete."
fi

# Stage 4: RL-2 (4-view GRPO from Stage 3)
STAGE4_DIR="$RUN_ROOT/stage4_rl"
if [[ ! -s "$STAGE4_DIR/step_$STEPS/model.safetensors" ]]; then
  echo "[$(date -Is)] Launching Stage 4: RL-2 (4-view GRPO 100 steps from Stage 3 TTT-2)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  WANDB_MODE=disabled \
  "$PYTHON_BIN" -u scripts/train_codet5_postttt_rl.py \
    --mode grpo \
    --credit-assignment cell \
    --augmentation-views 4 \
    --group-size 8 \
    --temperature 0.5 \
    --top-p 0.95 \
    --learning-rate 1e-6 \
    --kl-coef 0.01 \
    --sft-coef 0.25 \
    --global-advantage-coef 1.0 \
    --cell-advantage-coef 1.0 \
    --generalization-minimum-weight 0.5 \
    --generalization-consistency-weight 0.25 \
    --generalization-advantage-coef 1.0 \
    --policy-microbatch-size 4 \
    --rollout-preflight-steps 10 \
    --rollout-min-mapped-step-fraction 0.0 \
    --rollout-min-dimension-step-fraction 0.0 \
    --rollout-min-active-policy-step-fraction 0.0 \
    --model-path "$STAGE3_DIR/step_$STEPS" \
    --challenge-path "$CHALLENGES" \
    --output-dir "$STAGE4_DIR" \
    --steps "$STEPS" \
    --milestones "$STEPS" \
    --seed "$SEED" \
    2>&1 | tee "$RUN_ROOT/stage4_rl.log"
else
  echo "[$(date -Is)] Stage 4: RL-2 already complete."
fi

echo "=========================================================================="
echo "Training stages complete. Launching AIRV Evaluation on all 5 Checkpoints."
echo "=========================================================================="

evaluate_checkpoint() {
  local label="$1" checkpoint="$2"
  local marker="$RUN_ROOT/evals/${label}_seed${SEED}.complete"
  if [[ -s "$marker" ]]; then
    echo "[$(date -Is)] Evaluation already complete for $label"
    return
  fi

  local report_prefix="${RUN_ID}_${label}_seed${SEED}_airv${INFERENCE_ITEMS}"
  local started_at
  started_at="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "[$(date -Is)] Evaluating $label at checkpoint: $checkpoint"

  env \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    WANDB_MODE=disabled \
    CUDA_VISIBLE_DEVICES=0 \
    PYTHONPATH="$ROOT_DIR" \
    MODEL_CONFIG_MODULES=src.modules.config.model_configs.codet5_small_airv_decode_only \
    ARC_DATA_PATH="$CHALLENGES" \
    DATA_PATH="$CHALLENGES" \
    TEST_MODE=1 \
    ARC_TEST_MODE_PRESERVE_MODEL_ITEM_TARGETS=true \
    TEST_MODE_SAMPLE_SEED="$SEED" \
    TEST_MODE_NUM_TASKS=100 \
    TOTAL_TIME_MINUTES=720 \
    BUFFER_TIME_MINUTES=10 \
    SE=1 \
    GROUP_SIZE=100 \
    GLOBAL_TTT_ENABLED=false \
    TEST_MODE_TTT_ITEMS=0 \
    TEST_MODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" \
    CODET5_AIRV_DECODE_INFERENCE_ITEMS="$INFERENCE_ITEMS" \
    CODET5_SMALL_MODEL_PATH="$checkpoint" \
    PRESERVE_FINETUNED_MODEL=true \
    CODET5_EVAL_BATCH_SIZE=16 \
    CODET5_PREVIEW_INTERVAL_BATCHES=0 \
    CODET5_LBR_ENABLED=0 \
    CODET5_GENERATION_MODE=standard \
    CODET5_LEGACY_METADATA_ENABLED=false \
    CODET5_GRID_FEATURES_ENABLED=false \
    CODET5_DIFFERENCE_MAP_ENABLED=false \
    CODET5_NVARC_NOTEBOOK_RERANK_ENABLED=false \
    CODET5_SYMBOLIC_FILTERS_ENABLED=false \
    SIDECARRANK_AIRV_ENABLED=false \
    "$PYTHON_BIN" -m src.main_implicit_grid_search --max-combinations 1 \
      --report-prefix "$report_prefix" \
      --title "CodeT5 Alternating TTT-RL $label AIRV" \
      --run-title "${RUN_ID}_${label}"

  "$PYTHON_BIN" - "$ROOT_DIR" "$RUN_ROOT" "$label" "$report_prefix" "$started_at" "$SEED" <<'PY'
import json
from pathlib import Path
import sys

root, run_root, label, prefix, started_at, eval_seed = sys.argv[1:]
reports = sorted(
    Path(root, "test_reports").glob(f"{prefix}*.json"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)
if not reports:
    raise SystemExit(f"no report found for {prefix}")
payload = {
    "label": label,
    "report": str(reports[0]),
    "started_at": started_at,
}
marker = Path(run_root, "evals", f"{label}_seed{eval_seed}.complete")
marker.write_text(json.dumps(payload, indent=2) + "\n")
print(f"Recorded evaluation for {label}: {reports[0]}")
PY
}

evaluate_checkpoint "0_base" "$SOURCE_MODEL"
evaluate_checkpoint "1_ttt1" "$STAGE1_DIR/step_$STEPS"
evaluate_checkpoint "2_rl1" "$STAGE2_DIR/step_$STEPS"
evaluate_checkpoint "3_ttt2" "$STAGE3_DIR/step_$STEPS"
evaluate_checkpoint "4_rl2" "$STAGE4_DIR/step_$STEPS"

echo "=========================================================================="
echo "All evaluations complete! Synthesizing results."
echo "=========================================================================="

"$PYTHON_BIN" - "$RUN_ROOT" <<'PY'
import json
from pathlib import Path
import sys

run_root = Path(sys.argv[1])
labels = ["0_base", "1_ttt1", "2_rl1", "3_ttt2", "4_rl2"]
summary = []

for label in labels:
    marker = run_root / "evals" / f"{label}_seed515151.complete"
    if not marker.exists():
        print(f"Missing evaluation marker for {label}")
        continue
    data = json.loads(marker.read_text())
    report_file = Path(data["report"])
    report = json.loads(report_file.read_text())

    metrics = report.get("metrics", {})
    summary.append({
        "label": label,
        "exact_match_acc": metrics.get("exact_match_accuracy", 0.0),
        "pass_at_1": metrics.get("pass_at_1", 0.0),
        "pass_at_2": metrics.get("pass_at_2", 0.0),
        "pass_at_5": metrics.get("pass_at_5", 0.0),
        "pass_at_10": metrics.get("pass_at_10", 0.0),
        "pass_at_100": metrics.get("pass_at_100", 0.0),
        "pass_at_1000": metrics.get("pass_at_1000", 0.0),
        "report": str(report_file),
    })

print("\n--- ALTERNATING TTT <-> RL EXPERIMENT SUMMARY ---")
print(f"{'Label':<10} | {'Pass@1':<8} | {'Pass@2':<8} | {'Pass@5':<8} | {'Pass@10':<8} | {'Pass@100':<8} | {'Exact Acc':<10}")
print("-" * 75)
for s in summary:
    print(f"{s['label']:<10} | {s['pass_at_1']:<8.4f} | {s['pass_at_2']:<8.4f} | {s['pass_at_5']:<8.4f} | {s['pass_at_10']:<8.4f} | {s['pass_at_100']:<8.4f} | {s['exact_match_acc']:<10.4f}")

(run_root / "summary.json").write_text(json.dumps(summary, indent=2))
PY
