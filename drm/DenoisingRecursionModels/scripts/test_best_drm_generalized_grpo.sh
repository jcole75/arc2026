#!/usr/bin/env bash
set -euo pipefail

# Test Generalized GRPO on the best post-TTT DRM checkpoint.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
EVAL_DATA="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64"

# Source post-TTT checkpoint: edit_elastic step_2000 (post-TTT winner)
SOURCE_CHECKPOINT="${DRM_POST_TTT_CHECKPOINT:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805/edit_elastic/checkpoints/step_2000}"
SOURCE_CONFIG="${DRM_POST_TTT_CONFIG:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805/edit_elastic/checkpoints/all_config.yaml}"
EVAL_CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"

OUT_DIR="${DRM_RL_OUT_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1225k_generalized_grpo100_20260805}"

cd "$ROOT"

for path in "$PY" "$SOURCE_CHECKPOINT" "$SOURCE_CONFIG" "$DATA" "$EVAL_DATA/eval_suite_manifest.json"; do
  [[ -e "$path" ]]
done

mkdir -p "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/run.log") 2>&1

echo "=========================================================================="
echo "Starting Generalized GRPO RL Test on Post-TTT DRM Checkpoint"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Output Directory:  $OUT_DIR"
echo "=========================================================================="

# Step 1: Run Generalized GRPO (augmentation-views=2 enables generalized_view_advantages)
if [[ ! -s "$OUT_DIR/step_100" ]]; then
  echo "Running 100 steps of Generalized GRPO RL..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" \
      --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$DATA" \
      --output-dir "$OUT_DIR" \
      --run-name "w2048-edit-elastic-step1225k-generalized-grpo100" \
      --steps 100 \
      --prompt-batch-size 1 \
      --group-size 2 \
      --augmentation-views 2 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1.0 \
      --learning-rate 1e-6 \
      --sft-coef 0.25 \
      --position-coef 1.0 \
      --entropy-coef 0.001 \
      --token-temperature 0.9 \
      --position-temperature 0.5 \
      --gradient-boundaries 4 \
      --checkpoint-interval 100 \
      --checkpoint-keep 1 \
      --max-grad-norm 1.0 \
      --seed 71001 \
      --wandb-mode disabled \
      --disable-compile
else
  echo "Generalized GRPO RL checkpoint step_100 already exists."
fi

# Step 2: Evaluate RL-adapted checkpoint with AIRV-64
mkdir -p "$OUT_DIR/eval"
METRICS_PATH="$OUT_DIR/eval/step_100/metrics.json"

if [[ ! -s "$METRICS_PATH" ]]; then
  echo "Evaluating Generalized GRPO step_100 checkpoint with AIRV-64..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" \
      --checkpoint "$OUT_DIR/step_100" \
      --output-dir "$OUT_DIR/eval" \
      --step 100 \
      global_batch_size=128 \
      "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" \
      eval_seed=20260803 \
      evaluators.0.pass_Ks='[1,2,5,10,64]'
else
  echo "AIRV-64 evaluation metrics already exist."
fi

# Step 3: Report final results
echo "=========================================================================="
echo "Generalized GRPO RL Test Complete"
echo "=========================================================================="
"$PY" - "$OUT_DIR" <<'PY_REPORT'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
m_path = out_dir / 'eval' / 'step_100' / 'metrics.json'
if m_path.exists():
    data = json.loads(m_path.read_text())['metrics']
    print(f"Results for Generalized GRPO RL (Step 100):")
    print(f"  pass@1:  {data.get('ARC/arc2_holdout30/pass@1', 0.0):.4f}")
    print(f"  pass@2:  {data.get('ARC/arc2_holdout30/pass@2', 0.0):.4f}")
    print(f"  pass@5:  {data.get('ARC/arc2_holdout30/pass@5', 0.0):.4f}")
    print(f"  pass@10: {data.get('ARC/arc2_holdout30/pass@10', 0.0):.4f}")
    print(f"  pass@64: {data.get('ARC/arc2_holdout30/pass@64', 0.0):.4f}")
    print(f"  Dense Accuracy: {data['all']['accuracy']:.4f}")
    print(f"  Exact Accuracy: {data['all']['exact_accuracy']:.4f}")
    print(f"  LM Loss:        {data['all']['lm_loss']:.4f}")
else:
    print("Metrics file not found.")
PY_REPORT

touch "$OUT_DIR/GENERALIZED_GRPO_TEST_COMPLETE"
