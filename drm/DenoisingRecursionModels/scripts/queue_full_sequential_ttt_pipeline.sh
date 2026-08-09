#!/usr/bin/env bash
set -euo pipefail

# Master Automated Pipeline:
# Step 1 (Batch Size Sweep B in {8, 16, 24, 32}) ->
# Step 2 (TTT Snapshot Resolution @ B*) ->
# Step 3 (AIRV Ladder & Recurrence Cycle c Follow-Up on S*)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_775000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITES_BASE="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites"

STEP1_RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_step1_batch_size_sweep_20260805"
STEP1_SENTINEL="$STEP1_RUN/STEP1_BATCH_SWEEP_COMPLETE"

if [[ ! -f "$STEP1_SENTINEL" ]]; then
  echo "[$(date -Is)] Master Orchestrator: Running Step 1 (Batch Size Sweep)..."
  "$ROOT/scripts/run_w1280_step1_batch_size_sweep.sh"
fi

echo "[$(date -Is)] Step 1 Complete! Extracting winning Batch Size B*..."
BEST_B=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["batch_size"])' "$STEP1_RUN/batch_size_sweep_summary.json")
echo "Winning Batch Size B* = $BEST_B"

# --------------------------------------------------------------------------
# Step 2: TTT Snapshot Fine Resolution @ B* (250, 500, 1000, 1500, 2000, 2500, 3500, 5000)
# --------------------------------------------------------------------------
STEP2_RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_step2_ttt_resolution_batch${BEST_B}_20260805"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"
TTT_STEPS=(250 500 1000 1500 2000 2500 3500 5000)
EVAL_BATCH=128
EVAL_SEED=20260803

cd "$ROOT"
mkdir -p "$STEP2_RUN/checkpoints" "$STEP2_RUN/evals_airv8"
exec > >(tee -a "$STEP2_RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting Step 2: TTT Snapshot Resolution @ Winning Batch Size B=$BEST_B"
echo "Output Directory: $STEP2_RUN"
echo "=========================================================================="

if [[ ! -s "$STEP2_RUN/checkpoints/step_5000" ]]; then
  echo "Running TTT fine-tuning with batch size B=$BEST_B up to 5,000 steps..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$STEP2_RUN/checkpoints" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 25 --checkpoint-every 250 --recovery-keep 7 \
      --ema-snapshot-steps 250 500 1000 1500 2000 2500 3500 5000 --wandb-mode disabled \
      global_batch_size="$BEST_B"
fi

echo "Screening Step 2 TTT snapshots with AIRV-8..."
for s in "${TTT_STEPS[@]}"; do
  m_path="$STEP2_RUN/evals_airv8/step_$s/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating step_$s with AIRV-8..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$STEP2_RUN/checkpoints/step_$s" \
        --output-dir "$STEP2_RUN/evals_airv8" --step "$s" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,8]'
  fi
done

# Select Single Best TTT Checkpoint S*
"$PY" - "$STEP2_RUN" <<'PY_STEP2_SELECT'
import json, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
steps = [250, 500, 1000, 1500, 2000, 2500, 3500, 5000]
rows = []

for s in steps:
    m_file = run_dir / 'evals_airv8' / f'step_{s}' / 'metrics.json'
    if m_file.exists():
        data = json.loads(m_file.read_text())['metrics']
        rows.append({
            'ttt_step': s,
            'pass@1': data.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': data.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@8': data.get('ARC/arc2_holdout30/pass@8', 0.0),
            'dense_accuracy': data['all']['accuracy'],
            'lm_loss': data['all']['lm_loss']
        })

winner = max(rows, key=lambda x: (x['pass@2'], x['pass@1'], x['pass@8'], x['dense_accuracy']))
result = {'rows': rows, 'winner': winner}
(run_dir / 'step2_winner.json').write_text(json.dumps(result, indent=2) + '\n')
print(f"Step 2 Selection: Winner TTT Checkpoint S* = step_{winner['ttt_step']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f})")
PY_STEP2_SELECT

BEST_S=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_step"])' "$STEP2_RUN/step2_winner.json")
touch "$STEP2_RUN/STEP2_TTT_RESOLUTION_COMPLETE"

# --------------------------------------------------------------------------
# Step 3: Follow-Up AIRV Ladder & Recurrence Cycle c Sweep on S*
# --------------------------------------------------------------------------
STEP3_RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_step3_followup_step${BEST_S}_20260805"
mkdir -p "$STEP3_RUN/airv_ladder" "$STEP3_RUN/cycles_sweep"
exec > >(tee -a "$STEP3_RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting Step 3: Follow-Up AIRV Ladder & Cycles (c) Sweep on Winner Step $BEST_S"
echo "Output Directory: $STEP3_RUN"
echo "=========================================================================="

AIRV_COUNTS=(8 16 32 64 128)
CYCLE_COUNTS=(1 2 4 6 8)

echo "Evaluating AIRV Ladder on Winner step_$BEST_S..."
for a in "${AIRV_COUNTS[@]}"; do
  m_path="$STEP3_RUN/airv_ladder/airv${a}/metrics.json"
  suite_dir="$SUITES_BASE/aug${a}"
  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating AIRV-$a..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$STEP2_RUN/checkpoints/step_$BEST_S" \
        --output-dir "$STEP3_RUN/airv_ladder/airv${a}" --step "$BEST_S" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$suite_dir]" "data_paths_test=[$suite_dir]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks="[1,2,5,10,${a}]"
  fi
done

echo "Evaluating Recurrence Cycle Depth c Sweep on Winner step_$BEST_S..."
for c in "${CYCLE_COUNTS[@]}"; do
  m_path="$STEP3_RUN/cycles_sweep/c${c}/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating L_cycles=$c (AIRV-8)..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$STEP2_RUN/checkpoints/step_$BEST_S" \
        --output-dir "$STEP3_RUN/cycles_sweep/c${c}" --step "$BEST_S" \
        global_batch_size="$EVAL_BATCH" \
        arch.L_cycles="$c" \
        "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,8]'
  fi
done

# Step 3 Final Report Synthesis
"$PY" - "$STEP3_RUN" "$STEP1_RUN" "$STEP2_RUN" <<'PY_STEP3_REPORT'
import json, sys
from pathlib import Path

step3_dir = Path(sys.argv[1])
step1_dir = Path(sys.argv[2])
step2_dir = Path(sys.argv[3])

b_winner = json.loads((step1_dir / 'batch_size_sweep_summary.json').read_text())['winner']
s_winner = json.loads((step2_dir / 'step2_winner.json').read_text())['winner']

airvs = [8, 16, 32, 64, 128]
cycles = [1, 2, 4, 6, 8]

airv_res = {}
for a in airvs:
    m_file = step3_dir / 'airv_ladder' / f'airv{a}' / 'metrics.json'
    if m_file.exists():
        d = json.loads(m_file.read_text())['metrics']
        airv_res[a] = {
            'pass@1': d.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': d.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@max': d.get(f'ARC/arc2_holdout30/pass@{a}', 0.0),
            'dense_acc': d['all']['accuracy'],
            'lm_loss': d['all']['lm_loss']
        }

cycle_res = {}
for c in cycles:
    m_file = step3_dir / 'cycles_sweep' / f'c{c}' / 'metrics.json'
    if m_file.exists():
        d = json.loads(m_file.read_text())['metrics']
        cycle_res[c] = {
            'pass@1': d.get('ARC/arc2_holdout30/pass@1', 0.0),
            'pass@2': d.get('ARC/arc2_holdout30/pass@2', 0.0),
            'pass@8': d.get('ARC/arc2_holdout30/pass@8', 0.0),
            'dense_acc': d['all']['accuracy'],
            'lm_loss': d['all']['lm_loss']
        }

grand = {
    'step1_batch_size_winner': b_winner,
    'step2_ttt_step_winner': s_winner,
    'step3_airv_ladder': airv_res,
    'step3_cycles_sweep': cycle_res
}
(step3_dir / 'grand_final_summary.json').write_text(json.dumps(grand, indent=2) + '\n')
print(f"Grand Pipeline Complete! Winning Batch Size B*={b_winner['batch_size']}, Winning TTT Step S*={s_winner['ttt_step']}")
PY_STEP3_REPORT

touch "$STEP3_RUN/PIPELINE_FULLY_COMPLETE"
echo "Entire 3-step sequential TTT pipeline fully completed!"
