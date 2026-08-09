#!/usr/bin/env bash
set -euo pipefail

# Step 1: TTT Batch Size Sweep for Width-1280 Step 775k
# Test batch sizes B in {8, 16, 24, 32} with TTT snapshots at 500, 1000, 1500, 2000, 2500 screened at AIRV-8.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_775000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITE_AUG8="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug8"

RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_step1_batch_size_sweep_20260805"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"

BATCH_SIZES=(8 16 24 32)
STEPS=(500 1000 1500 2000 2500)
EVAL_BATCH=128
EVAL_SEED=20260803

cd "$ROOT"

for path in "$PY" "$SOURCE_CHECKPOINT" "$TRAIN_DATA/eval_suite_manifest.json" "$SUITE_AUG8/eval_suite_manifest.json"; do
  [[ -s "$path" || -f "$path" ]]
done

mkdir -p "$RUN"
exec > >(tee -a "$RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Width-1280 Step 1: Batch Size Sweep (B in {8, 16, 24, 32})"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Output Directory:  $RUN"
echo "=========================================================================="

for b in "${BATCH_SIZES[@]}"; do
  arm_dir="$RUN/batch_${b}"
  mkdir -p "$arm_dir/checkpoints" "$arm_dir/evals_airv8"

  echo "--------------------------------------------------------------------------"
  echo "Fine-tuning Arm: Batch Size $b (500..2500 steps)"
  echo "--------------------------------------------------------------------------"

  if [[ ! -s "$arm_dir/checkpoints/step_2500" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
        --output-dir "$arm_dir/checkpoints" --adapt-epochs 2500 --max-steps 2500 \
        --log-every 25 --checkpoint-every 500 --recovery-keep 5 \
        --ema-snapshot-steps 500 1000 1500 2000 2500 --wandb-mode disabled \
        global_batch_size="$b"
  fi

  echo "Screening Batch Size $b TTT snapshots with AIRV-8..."
  for s in "${STEPS[@]}"; do
    m_path="$arm_dir/evals_airv8/step_$s/metrics.json"
    if [[ ! -s "$m_path" ]]; then
      echo "  Evaluating batch_$b step_$s with AIRV-8..."
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$arm_dir/checkpoints/step_$s" \
          --output-dir "$arm_dir/evals_airv8" --step "$s" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITE_AUG8]" "data_paths_test=[$SUITE_AUG8]" \
          eval_seed="$EVAL_SEED" \
          evaluators.0.pass_Ks='[1,2,5,8]'
    fi
  done
done

# Step 1 Final Report
echo "=========================================================================="
echo "FINAL REPORT: Step 1 Batch Size Sweep Complete"
echo "=========================================================================="

"$PY" - "$RUN" <<'PY_REPORT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
batch_sizes = [8, 16, 24, 32]
steps = [500, 1000, 1500, 2000, 2500]

summary = {}
all_rows = []

for b in batch_sizes:
    b_rows = []
    for s in steps:
        m_file = run_dir / f'batch_{b}' / 'evals_airv8' / f'step_{s}' / 'metrics.json'
        if m_file.exists():
            data = json.loads(m_file.read_text())['metrics']
            row = {
                'batch_size': b,
                'ttt_step': s,
                'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
                'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
                'pass@8': data.get('ARC/arc2_holdout30/pass@8', 0.0),
                'dense_accuracy': data['all']['accuracy'],
                'lm_loss': data['all']['lm_loss']
            }
            b_rows.append(row)
            all_rows.append(row)
    summary[f'batch_{b}'] = b_rows

winner = max(all_rows, key=lambda x: (x['pass@2'], x['pass@1'], x['pass@8'], x['dense_accuracy']))
result = {'batch_summary': summary, 'winner': winner}
(run_dir / 'batch_size_sweep_summary.json').write_text(json.dumps(result, indent=2) + '\n')

print("\n--- TTT Batch Size Sweep Comparison (AIRV-8) ---")
print(f"{'Batch Size':<10} | {'TTT Step':<10} | {'pass@1':<8} | {'pass@2':<8} | {'pass@8':<8} | {'Dense Acc':<10} | {'LM Loss':<8}")
print("-" * 75)
for r in all_rows:
    p1, p2, p8 = r['pass@1'], r['pass@2'], r['pass@8']
    da, loss = r['dense_accuracy'], r['lm_loss']
    print(f"B={r['batch_size']:<8} | step_{r['ttt_step']:<5} | {p1:<8.4f} | {p2:<8.4f} | {p8:<8.4f} | {da:<10.4f} | {loss:<8.4f}")

print(f"\nWinner Selection: Batch Size B={winner['batch_size']} at Step {winner['ttt_step']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f}, dense_acc={winner['dense_accuracy']:.4f})")
PY_REPORT

touch "$RUN/STEP1_BATCH_SWEEP_COMPLETE"
echo "Step 1 Batch Size Sweep complete!"
