#!/usr/bin/env bash
set -euo pipefail

# Width-1280 step 775000 checkpoint TTT evaluation:
# TTT fine-tuning up to 10,000 steps with snapshots at 2500, 5000, 7500, 10000.
# AIRV-8 screening across snapshots -> select winner -> AIRV-128 follow-up.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_775000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITES_BASE="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites"

RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w1280_step775k_airv8_select128_20260805}"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"
TTT_BATCH=16
EVAL_BATCH=128
EVAL_SEED=20260803
STEPS=(2500 5000 7500 10000)

cd "$ROOT"
for path in \
  "$PY" \
  "$SOURCE_CHECKPOINT" \
  "$SOURCE_CHECKPOINT.VALIDATED" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$SUITES_BASE/aug8/eval_suite_manifest.json" \
  "$SUITES_BASE/aug128/eval_suite_manifest.json"
do
  [[ -s "$path" || -f "$path" ]]
done

mkdir -p "$RUN/checkpoints" "$RUN/evals_airv8" "$RUN/eval_airv128_selected"

exec > >(tee -a "$RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Width-1280 Step 775k Evaluation Suite"
echo "TTT Snapshots: 2500, 5000, 7500, 10000 -> AIRV-8 Screening -> AIRV-128 Winner"
echo "Run Directory: $RUN"
echo "=========================================================================="

# Step 1: Run TTT fine-tuning up to 10,000 steps with snapshots at 2500, 5000, 7500, 10000
if [[ ! -s "$RUN/checkpoints/step_10000" ]]; then
  echo "Running TTT fine-tuning for width-1280 step 775k (10,000 max steps, batch $TTT_BATCH)..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN/checkpoints" --adapt-epochs 10000 --max-steps 10000 \
      --log-every 25 --checkpoint-every 2500 --recovery-keep 7 \
      --ema-snapshot-steps 2500 5000 7500 10000 --wandb-mode disabled \
      global_batch_size="$TTT_BATCH"
else
  echo "TTT fine-tuning checkpoints (step_10000) already present."
fi

# Step 2: Screen each snapshot (2500, 5000, 7500, 10000) with AIRV-8
echo "Screening TTT snapshots with AIRV-8..."
for step in "${STEPS[@]}"; do
  m_path="$RUN/evals_airv8/step_$step/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating step_$step with AIRV-8..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN/checkpoints/step_$step" \
        --output-dir "$RUN/evals_airv8" --step "$step" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,8]'
  else
    echo "  step_$step AIRV-8 metrics already exist."
  fi
done

# Step 3: Run selection script to identify the best TTT step
echo "Selecting best TTT step based on AIRV-8 metrics..."
"$PY" - "$RUN" <<'PY_SELECT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
rows = []
for s in (2500, 5000, 7500, 10000):
    m_file = run_dir / 'evals_airv8' / f'step_{s}' / 'metrics.json'
    if m_file.exists():
        data = json.loads(m_file.read_text())['metrics']
        rows.append({
            'ttt_steps': s,
            'ttt_examples': s * 16,
            'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@8': data.get('ARC/arc2_holdout30/pass@8', 0.0),
            'dense_accuracy': data['all']['accuracy'],
            'exact_accuracy': data['all']['exact_accuracy'],
            'lm_loss': data['all']['lm_loss']
        })

winner = max(rows, key=lambda x: (x['pass@2'], x['pass@1'], x['pass@8'], x['dense_accuracy']))
result = {'rows': rows, 'winner': winner}
(run_dir / 'airv8_selection.json').write_text(json.dumps(result, indent=2) + '\n')
print(f"AIRV-8 Selection: Winner = step_{winner['ttt_steps']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f})")
PY_SELECT

WINNER_STEP=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_steps"])' "$RUN/airv8_selection.json")

# Step 4: Evaluate the winning TTT step with AIRV-128
echo "Evaluating winner (step_$WINNER_STEP) with AIRV-128..."
m128_path="$RUN/eval_airv128_selected/step_$WINNER_STEP/metrics.json"
if [[ ! -s "$m128_path" ]]; then
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$RUN/checkpoints/step_$WINNER_STEP" \
      --output-dir "$RUN/eval_airv128_selected" --step "$WINNER_STEP" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES_BASE/aug128]" "data_paths_test=[$SUITES_BASE/aug128]" \
      eval_seed="$EVAL_SEED" \
      evaluators.0.pass_Ks='[1,2,5,10,128]'
else
  echo "  Winner step_$WINNER_STEP AIRV-128 metrics already exist."
fi

# Step 5: Final Report
echo "=========================================================================="
echo "FINAL REPORT: Width-1280 Step 775k Evaluation Suite Complete"
echo "=========================================================================="

"$PY" - "$RUN" <<'PY_REPORT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
sel_file = run_dir / 'airv8_selection.json'
sel_data = json.loads(sel_file.read_text())
winner_step = sel_data['winner']['ttt_steps']

m128_file = run_dir / 'eval_airv128_selected' / f'step_{winner_step}' / 'metrics.json'
m128 = {}
if m128_file.exists():
    m128 = json.loads(m128_file.read_text())['metrics']

summary = {
    'airv8_rows': sel_data['rows'],
    'winner_step': winner_step,
    'airv128_metrics': {
        'pass@1': m128.get('ARC/arc2_holdout30/pass@1'),
        'pass@2': m128.get('ARC/arc2_holdout30/pass@2'),
        'pass@5': m128.get('ARC/arc2_holdout30/pass@5'),
        'pass@10': m128.get('ARC/arc2_holdout30/pass@10'),
        'pass@128': m128.get('ARC/arc2_holdout30/pass@128'),
        'dense_accuracy': m128.get('all', {}).get('accuracy'),
        'exact_accuracy': m128.get('all', {}).get('exact_accuracy'),
        'lm_loss': m128.get('all', {}).get('lm_loss')
    }
}

(run_dir / 'final_summary.json').write_text(json.dumps(summary, indent=2) + '\n')

print("\n--- AIRV-8 Screening Curve ---")
print(f"{'TTT Step':<10} | {'pass@1':<8} | {'pass@2':<8} | {'pass@8':<8} | {'Dense Acc':<10} | {'LM Loss':<8}")
print("-" * 65)
for r in summary['airv8_rows']:
    p1 = r['pass@1'] if r['pass@1'] is not None else 0.0
    p2 = r['pass@2'] if r['pass@2'] is not None else 0.0
    p8 = r['pass@8'] if r['pass@8'] is not None else 0.0
    print(f"{r['ttt_steps']:<10} | {p1:<8.4f} | {p2:<8.4f} | {p8:<8.4f} | {r['dense_accuracy']:<10.4f} | {r['lm_loss']:<8.4f}")

print(f"\n--- AIRV-128 Follow-Up (Selected Winner: Step {winner_step}) ---")
m = summary['airv128_metrics']
p1 = m['pass@1'] if m['pass@1'] is not None else 0.0
p2 = m['pass@2'] if m['pass@2'] is not None else 0.0
p5 = m['pass@5'] if m['pass@5'] is not None else 0.0
p10 = m['pass@10'] if m['pass@10'] is not None else 0.0
p128 = m['pass@128'] if m['pass@128'] is not None else 0.0
da = m['dense_accuracy'] if m['dense_accuracy'] is not None else 0.0
print(f"{'Winner Step':<12} | {'pass@1':<8} | {'pass@2':<8} | {'pass@5':<8} | {'pass@10':<8} | {'pass@128':<8} | {'Dense Acc':<10}")
print("-" * 80)
print(f"step_{winner_step:<7} | {p1:<8.4f} | {p2:<8.4f} | {p5:<8.4f} | {p10:<8.4f} | {p128:<8.4f} | {da:<10.4f}")
PY_REPORT

touch "$RUN/AIRV8_SELECT_AIRV128_COMPLETE"
echo "Width-1280 step 775k evaluation suite complete!"
