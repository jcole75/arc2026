#!/usr/bin/env bash
set -euo pipefail

# Matched fixed-C4 vs edit+elastic head-to-head at step 1225000.
# TTT checkpoints saved at steps 500, 1000, 1500, 2000.
# Screen intermediate TTT steps with AIRV-8, select winner, follow up with AIRV-64.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
MODEL_ROOT="/media/jcole75/8T/arc2026-models/drm/w2048_headtohead_from900k_20260801"
PRETRAIN_STEP=1225000
CONTROL_SOURCE="$MODEL_ROOT/control/step_$PRETRAIN_STEP"
EDIT_SOURCE="$MODEL_ROOT/edit_elastic/step_$PRETRAIN_STEP"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITES_BASE="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites"

RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_headtohead_step1225k_airv8_select64_20260805}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_halt_detached_arc2_eval
EDIT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
EVAL_BATCH=128
EVAL_SEED=20260803
STEPS=(500 1000 1500 2000)

cd "$ROOT"
for path in \
  "$PY" \
  "$CONTROL_SOURCE" \
  "$CONTROL_SOURCE.VALIDATED" \
  "$EDIT_SOURCE" \
  "$EDIT_SOURCE.VALIDATED" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$SUITES_BASE/aug8/eval_suite_manifest.json" \
  "$SUITES_BASE/aug64/eval_suite_manifest.json"
do
  [[ -s "$path" || -f "$path" ]]
done

mkdir -p "$RUN/control/checkpoints" "$RUN/control/evals_airv8" "$RUN/control/eval_airv64_selected" \
         "$RUN/edit_elastic/checkpoints" "$RUN/edit_elastic/evals_airv8" "$RUN/edit_elastic/eval_airv64_selected"

exec > >(tee -a "$RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Head-to-Head Step 1225k Screening: AIRV-8 (500,1000,1500,2000) -> AIRV-64"
echo "Run directory: $RUN"
echo "=========================================================================="

# Process both arms: edit_elastic and control
for ARM in edit_elastic control; do
  if [[ "$ARM" == "edit_elastic" ]]; then
    SOURCE="$EDIT_SOURCE"
    CONFIG="$EDIT_CONFIG"
    TTT_BATCH=12
  else
    SOURCE="$CONTROL_SOURCE"
    CONFIG="$CONTROL_CONFIG"
    TTT_BATCH=16
  fi

  ARM_DIR="$RUN/$ARM"
  echo "--- Processing Arm: $ARM ---"

  # Step 1: Run TTT to generate checkpoints at steps 500, 1000, 1500, 2000
  if [[ ! -s "$ARM_DIR/checkpoints/step_2000" ]]; then
    echo "Running TTT fine-tuning for $ARM (2000 max steps, batch $TTT_BATCH, snapshots at 500, 1000, 1500, 2000)..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
        --output-dir "$ARM_DIR/checkpoints" --adapt-epochs 2000 --max-steps 2000 \
        --log-every 25 --checkpoint-every 500 --recovery-keep 7 \
        --ema-snapshot-steps 500 1000 1500 2000 --wandb-mode disabled \
        global_batch_size="$TTT_BATCH"
  else
    echo "TTT fine-tuning checkpoints for $ARM already present."
  fi

  # Step 2: Screen each snapshot (500, 1000, 1500, 2000) with AIRV-8
  echo "Screening TTT steps with AIRV-8 for $ARM..."
  for step in "${STEPS[@]}"; do
    m_path="$ARM_DIR/evals_airv8/step_$step/metrics.json"
    if [[ ! -s "$m_path" ]]; then
      echo "  Evaluating step_$step with AIRV-8..."
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$ARM_DIR/checkpoints/step_$step" \
          --output-dir "$ARM_DIR/evals_airv8" --step "$step" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
          eval_seed="$EVAL_SEED" \
          evaluators.0.pass_Ks='[1,2,5,8]'
    else
      echo "  step_$step AIRV-8 metrics already exist."
    fi
  done

  # Step 3: Run selection script to identify the best TTT step
  echo "Selecting best TTT step for $ARM based on AIRV-8 metrics..."
  "$PY" - "$ARM_DIR" <<'PY_SELECT'
import json, sys
from pathlib import Path
arm_dir = Path(sys.argv[1])
rows = []
for s in (500, 1000, 1500, 2000):
    m_file = arm_dir / 'evals_airv8' / f'step_{s}' / 'metrics.json'
    if m_file.exists():
        data = json.loads(m_file.read_text())['metrics']
        rows.append({
            'ttt_steps': s,
            'ttt_examples': s * 12,
            'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@8': data.get('ARC/arc2_holdout30/pass@8', 0.0),
            'dense_accuracy': data['all']['accuracy'],
            'exact_accuracy': data['all']['exact_accuracy'],
            'lm_loss': data['all']['lm_loss']
        })
winner = max(rows, key=lambda x: (x['pass@2'], x['pass@1'], x['pass@8'], x['dense_accuracy']))
result = {'rows': rows, 'winner': winner}
(arm_dir / 'airv8_selection.json').write_text(json.dumps(result, indent=2) + '\n')
print(f"AIRV-8 Selection for {arm_dir.name}: Winner = step_{winner['ttt_steps']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f})")
PY_SELECT

  WINNER_STEP=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_steps"])' "$ARM_DIR/airv8_selection.json")

  # Step 4: Evaluate the winning TTT step with AIRV-64
  echo "Evaluating winner (step_$WINNER_STEP) with AIRV-64 for $ARM..."
  m64_path="$ARM_DIR/eval_airv64_selected/step_$WINNER_STEP/metrics.json"
  if [[ ! -s "$m64_path" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$ARM_DIR/checkpoints/step_$WINNER_STEP" \
        --output-dir "$ARM_DIR/eval_airv64_selected" --step "$WINNER_STEP" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug64]" "data_paths_test=[$SUITES_BASE/aug64]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,10,64]'
  else
    echo "  Winner step_$WINNER_STEP AIRV-64 metrics already exist."
  fi
done

# Step 5: Generate & print summary comparison report
echo "=========================================================================="
echo "FINAL REPORT: DRM Head-to-Head Step 1225k (AIRV-8 Screening -> AIRV-64 Winner)"
echo "=========================================================================="

"$PY" - "$RUN" <<'PY_REPORT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
summary = {}

for arm in ['edit_elastic', 'control']:
    arm_dir = run_dir / arm
    sel_file = arm_dir / 'airv8_selection.json'
    if sel_file.exists():
        sel_data = json.loads(sel_file.read_text())
        winner_step = sel_data['winner']['ttt_steps']

        m64_file = arm_dir / 'eval_airv64_selected' / f'step_{winner_step}' / 'metrics.json'
        m64 = {}
        if m64_file.exists():
            m64 = json.loads(m64_file.read_text())['metrics']

        summary[arm] = {
            'airv8_rows': sel_data['rows'],
            'winner_step': winner_step,
            'airv64_metrics': {
                'pass@1': m64.get('ARC/arc2_holdout30/pass@1'),
                'pass@2': m64.get('ARC/arc2_holdout30/pass@2'),
                'pass@5': m64.get('ARC/arc2_holdout30/pass@5'),
                'pass@10': m64.get('ARC/arc2_holdout30/pass@10'),
                'pass@64': m64.get('ARC/arc2_holdout30/pass@64'),
                'dense_accuracy': m64.get('all', {}).get('accuracy'),
                'exact_accuracy': m64.get('all', {}).get('exact_accuracy'),
                'lm_loss': m64.get('all', {}).get('lm_loss')
            }
        }

(run_dir / 'final_summary.json').write_text(json.dumps(summary, indent=2) + '\n')

print("\n--- AIRV-8 Screening Curve (ARC2 Holdout30) ---")
for arm, data in summary.items():
    print(f"\nArm: {arm}")
    print(f"{'TTT Step':<10} | {'pass@1':<8} | {'pass@2':<8} | {'pass@8':<8} | {'Dense Acc':<10} | {'LM Loss':<8}")
    print("-" * 65)
    for r in data['airv8_rows']:
        p1 = r['pass@1'] if r['pass@1'] is not None else 0.0
        p2 = r['pass@2'] if r['pass@2'] is not None else 0.0
        p8 = r['pass@8'] if r['pass@8'] is not None else 0.0
        print(f"{r['ttt_steps']:<10} | {p1:<8.4f} | {p2:<8.4f} | {p8:<8.4f} | {r['dense_accuracy']:<10.4f} | {r['lm_loss']:<8.4f}")

print("\n--- AIRV-64 Follow-Up Results (Selected Winners) ---")
print(f"{'Arm':<15} | {'Winner Step':<12} | {'pass@1':<8} | {'pass@2':<8} | {'pass@5':<8} | {'pass@10':<8} | {'pass@64':<8} | {'Dense Acc':<10}")
print("-" * 95)
for arm, data in summary.items():
    m = data['airv64_metrics']
    p1 = m['pass@1'] if m['pass@1'] is not None else 0.0
    p2 = m['pass@2'] if m['pass@2'] is not None else 0.0
    p5 = m['pass@5'] if m['pass@5'] is not None else 0.0
    p10 = m['pass@10'] if m['pass@10'] is not None else 0.0
    p64 = m['pass@64'] if m['pass@64'] is not None else 0.0
    da = m['dense_accuracy'] if m['dense_accuracy'] is not None else 0.0
    print(f"{arm:<15} | step_{data['winner_step']:<7} | {p1:<8.4f} | {p2:<8.4f} | {p5:<8.4f} | {p10:<8.4f} | {p64:<8.4f} | {da:<10.4f}")
PY_REPORT

touch "$RUN/AIRV8_SELECT_AIRV64_COMPLETE"
echo "Evaluation suite complete! Result summary saved to $RUN/final_summary.json"
