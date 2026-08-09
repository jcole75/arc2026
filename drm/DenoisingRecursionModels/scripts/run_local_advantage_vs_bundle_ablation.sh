#!/usr/bin/env bash
set -euo pipefail

# 3-Way Ablation Study: Local Advantage Only vs Generalized Bundle Advantage Only vs Combined
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
EVAL_DATA="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64"

# Best post-TTT DRM checkpoint: edit_elastic step_2000
SOURCE_CHECKPOINT="${DRM_POST_TTT_CHECKPOINT:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805/edit_elastic/checkpoints/step_2000}"
SOURCE_CONFIG="${DRM_POST_TTT_CONFIG:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805/edit_elastic/checkpoints/all_config.yaml}"
EVAL_CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"

BASE_RUN_DIR="/media/jcole75/8T/arc2026-runs/drm_w2048_advantage_ablation_20260805"

cd "$ROOT"

for path in "$PY" "$SOURCE_CHECKPOINT" "$SOURCE_CONFIG" "$DATA" "$EVAL_DATA/eval_suite_manifest.json"; do
  [[ -e "$path" ]]
done

mkdir -p "$BASE_RUN_DIR"
exec > >(tee -a "$BASE_RUN_DIR/ablation.log") 2>&1

echo "=========================================================================="
echo "Starting GRPO Advantage Ablation Study (Local vs Bundle vs Combined)"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Base Output Dir:   $BASE_RUN_DIR"
echo "=========================================================================="

run_ablation_arm() {
  local arm_name="$1"
  local local_coef="$2"
  local gen_coef="$3"
  local arm_dir="$BASE_RUN_DIR/$arm_name"

  echo "--------------------------------------------------------------------------"
  echo "Running Arm: $arm_name (local_coef=$local_coef, gen_coef=$gen_coef)"
  echo "--------------------------------------------------------------------------"

  mkdir -p "$arm_dir"

  if [[ ! -s "$arm_dir/step_100" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" \
        --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$DATA" \
        --output-dir "$arm_dir" \
        --run-name "w2048-$arm_name-rl100" \
        --steps 100 \
        --prompt-batch-size 1 \
        --group-size 2 \
        --augmentation-views 2 \
        --local-advantage-coef "$local_coef" \
        --generalization-advantage-coef "$gen_coef" \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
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
  fi

  mkdir -p "$arm_dir/eval"
  local m_path="$arm_dir/eval/step_100/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    echo "Evaluating $arm_name step_100 with AIRV-64..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py \
        --config-name "$EVAL_CONFIG" \
        --checkpoint "$arm_dir/step_100" \
        --output-dir "$arm_dir/eval" \
        --step 100 \
        global_batch_size=128 \
        "data_paths=[$EVAL_DATA]" \
        "data_paths_test=[$EVAL_DATA]" \
        eval_seed=20260803 \
        evaluators.0.pass_Ks='[1,2,5,10,64]'
  fi
}

# Arm 1: Local Advantage Only
run_ablation_arm "local_only" 1.0 0.0

# Arm 2: Generalized Bundle Advantage Only
run_ablation_arm "bundle_only" 0.0 1.0

# Arm 3: Combined (Both)
run_ablation_arm "combined" 1.0 1.0

# Generate Comparison Report
echo "=========================================================================="
echo "FINAL ABLATION REPORT: Local Advantage vs Bundle Advantage vs Combined"
echo "=========================================================================="

"$PY" - "$BASE_RUN_DIR" <<'PY_REPORT'
import json, sys
from pathlib import Path

base_dir = Path(sys.argv[1])
arms = ['local_only', 'bundle_only', 'combined']
results = []

for arm in arms:
    m_path = base_dir / arm / 'eval' / 'step_100' / 'metrics.json'
    if m_path.exists():
        data = json.loads(m_path.read_text())['metrics']
        results.append({
            'arm': arm,
            'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@5': data.get('ARC/arc2_holdout30/pass@5', 0.0),
            'pass@10': data.get('ARC/arc2_holdout30/pass@10', 0.0),
            'pass@64': data.get('ARC/arc2_holdout30/pass@64', 0.0),
            'dense_accuracy': data['all']['accuracy'],
            'exact_accuracy': data['all']['exact_accuracy'],
            'lm_loss': data['all']['lm_loss']
        })

(base_dir / 'ablation_summary.json').write_text(json.dumps(results, indent=2) + '\n')

print(f"{'Arm':<15} | {'pass@1':<8} | {'pass@2':<8} | {'pass@5':<8} | {'pass@10':<8} | {'pass@64':<8} | {'Dense Acc':<10} | {'LM Loss':<8}")
print("-" * 90)
for r in results:
    print(f"{r['arm']:<15} | {r['pass@1']:<8.4f} | {r['pass@2']:<8.4f} | {r['pass@5']:<8.4f} | {r['pass@10']:<8.4f} | {r['pass@64']:<8.4f} | {r['dense_accuracy']:<10.4f} | {r['lm_loss']:<8.4f}")
PY_REPORT

touch "$BASE_RUN_DIR/ADVANTAGE_ABLATION_COMPLETE"
