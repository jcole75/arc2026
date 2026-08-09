#!/usr/bin/env bash
set -euo pipefail

# Comprehensive Sweep for Width-1280 (Step 775k):
# 1. TTT Snapshot Fine Resolution (250, 500, 1000, 1500, 2000, 2500, 3500, 5000)
# 2. AIRV View Count Ladder (AIRV-2, AIRV-4, AIRV-8, AIRV-16, AIRV-32, AIRV-64, AIRV-128)
# 3. Recurrence Cycle Depth c Sweep (c=1, c=2, c=4, c=6, c=8)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_775000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITES_BASE="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites"

RUN="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w1280_ttt_airv_cycles_sweep_20260805}"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"
TTT_BATCH=16
EVAL_BATCH=128
EVAL_SEED=20260803

TTT_STEPS=(250 500 1000 1500 2000 2500 3500 5000)
AIRV_COUNTS=(2 4 8 16 32 64 128)
CYCLE_COUNTS=(1 2 4 6 8)

cd "$ROOT"

mkdir -p "$RUN/checkpoints" "$RUN/sweep_ttt_airv" "$RUN/sweep_cycles"
exec > >(tee -a "$RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Width-1280 TTT x AIRV x Recurrence Cycle (c) Sweep"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Run Directory:     $RUN"
echo "=========================================================================="

# --------------------------------------------------------------------------
# Phase 1: TTT Fine-Tuning up to 5,000 steps with fine snapshots
# --------------------------------------------------------------------------
if [[ ! -s "$RUN/checkpoints/step_5000" ]]; then
  echo "[$(date -Is)] Running TTT fine-tuning (5,000 max steps, batch $TTT_BATCH)..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN/checkpoints" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 25 --checkpoint-every 250 --recovery-keep 7 \
      --ema-snapshot-steps 250 500 1000 1500 2000 2500 3500 5000 --wandb-mode disabled \
      global_batch_size="$TTT_BATCH"
else
  echo "[$(date -Is)] TTT checkpoints up to step_5000 already exist."
fi

# --------------------------------------------------------------------------
# Phase 2: TTT Steps x AIRV Count 2D Matrix Sweep
# --------------------------------------------------------------------------
echo "[$(date -Is)] Running 2D Matrix Sweep: TTT Steps x AIRV View Count..."
for step in "${TTT_STEPS[@]}"; do
  for airv in "${AIRV_COUNTS[@]}"; do
    eval_dir="$RUN/sweep_ttt_airv/step_${step}_airv${airv}"
    m_path="$eval_dir/metrics.json"
    suite_dir="$SUITES_BASE/aug${airv}"

    if [[ ! -s "$m_path" ]]; then
      echo "  Evaluating step_$step with AIRV-$airv..."
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$RUN/checkpoints/step_$step" \
          --output-dir "$eval_dir" --step "$step" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$suite_dir]" "data_paths_test=[$suite_dir]" \
          eval_seed="$EVAL_SEED" \
          evaluators.0.pass_Ks="[1,2,5,10,${airv}]"
    fi
  done
done

# --------------------------------------------------------------------------
# Phase 3: Recurrence Cycle c Sweep on Winner TTT Snapshot (e.g. step 2500)
# --------------------------------------------------------------------------
BEST_TTT_STEP=2500
echo "[$(date -Is)] Running Recurrence Cycle (c) Sweep on TTT Step $BEST_TTT_STEP..."
for c in "${CYCLE_COUNTS[@]}"; do
  eval_dir="$RUN/sweep_cycles/step_${BEST_TTT_STEP}_c${c}_airv8"
  m_path="$eval_dir/metrics.json"

  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating step_$BEST_TTT_STEP with L_cycles=$c (AIRV-8)..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN/checkpoints/step_$BEST_TTT_STEP" \
        --output-dir "$eval_dir" --step "$BEST_TTT_STEP" \
        global_batch_size="$EVAL_BATCH" \
        L_cycles="$c" \
        "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,8]'
  fi
done

# --------------------------------------------------------------------------
# Phase 4: Final Report Synthesis
# --------------------------------------------------------------------------
echo "=========================================================================="
echo "FINAL REPORT: TTT x AIRV x Recurrence Cycle (c) Sweep Complete"
echo "=========================================================================="

"$PY" - "$RUN" <<'PY_SWEEP_REPORT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
steps = [250, 500, 1000, 1500, 2000, 2500, 3500, 5000]
airvs = [2, 4, 8, 16, 32, 64, 128]
cycles = [1, 2, 4, 6, 8]

# 1. 2D Matrix Report
matrix = {}
for s in steps:
    matrix[s] = {}
    for a in airvs:
        m_file = run_dir / 'sweep_ttt_airv' / f'step_{s}_airv{a}' / 'metrics.json'
        if m_file.exists():
            data = json.loads(m_file.read_text())['metrics']
            matrix[s][a] = {
                'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
                'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
                'pass@max': data.get(f'ARC/arc2_holdout30/pass@{a}', 0.0),
                'dense_acc': data['all']['accuracy'],
                'lm_loss': data['all']['lm_loss']
            }

# 2. Cycle (c) Report
cycle_res = {}
for c in cycles:
    m_file = run_dir / 'sweep_cycles' / f'step_2500_c{c}_airv8' / 'metrics.json'
    if m_file.exists():
        data = json.loads(m_file.read_text())['metrics']
        cycle_res[c] = {
            'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@8': data.get('ARC/arc2_holdout30/pass@8', 0.0),
            'dense_acc': data['all']['accuracy'],
            'lm_loss': data['all']['lm_loss']
        }

summary = {'ttt_x_airv_matrix': matrix, 'cycles_sweep': cycle_res}
(run_dir / 'sweep_summary.json').write_text(json.dumps(summary, indent=2) + '\n')

print("\n=== TTT Steps x AIRV Count Matrix (pass@1) ===")
header = f"{'TTT Step':<10} | " + " | ".join([f"AIRV-{a:<4}" for a in airvs])
print(header)
print("-" * len(header))
for s in steps:
    row_str = f"{s:<10} | "
    vals = []
    for a in airvs:
        p1 = matrix[s].get(a, {}).get('pass@1', 0.0)
        vals.append(f"{p1*100:5.2f}%")
    print(row_str + " | ".join(vals))

print("\n=== TTT Steps x AIRV Count Matrix (pass@max) ===")
print(header)
print("-" * len(header))
for s in steps:
    row_str = f"{s:<10} | "
    vals = []
    for a in airvs:
        pm = matrix[s].get(a, {}).get('pass@max', 0.0)
        vals.append(f"{pm*100:5.2f}%")
    print(row_str + " | ".join(vals))

print("\n=== Recurrence Cycle (c) Sweep at Step 2500 (AIRV-8) ===")
print(f"{'c (Cycles)':<12} | {'pass@1':<8} | {'pass@2':<8} | {'pass@8':<8} | {'Dense Acc':<10} | {'LM Loss':<8}")
print("-" * 65)
for c in cycles:
    d = cycle_res.get(c, {})
    p1, p2, p8 = d.get('pass@1', 0.0), d.get('pass@2', 0.0), d.get('pass@8', 0.0)
    da, loss = d.get('dense_acc', 0.0), d.get('lm_loss', 0.0)
    print(f"c={c:<10} | {p1:<8.4f} | {p2:<8.4f} | {p8:<8.4f} | {da:<10.4f} | {loss:<8.4f}")
PY_SWEEP_REPORT

touch "$RUN/SWEEP_COMPLETE"
echo "TTT x AIRV x Recurrence Cycle sweep complete!"
