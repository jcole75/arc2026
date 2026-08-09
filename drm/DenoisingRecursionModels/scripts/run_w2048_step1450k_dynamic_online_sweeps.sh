#!/usr/bin/env bash
set -euo pipefail

# Width-2048 Edit+Elastic Step 1,450,000 Dynamic Online Augmentations Sweeps Pipeline
# Sweeps Step 1 (Batch Size B in {16, 24, 32, 48}) and Step 2 (TTT Resolution up to 5,000 steps)
# with 100% dynamic, fresh, non-repeating online augmentations on every step.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic/step_1450000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITES_BASE="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites"

RUN_DIR="/media/jcole75/8T/arc2026-runs/drm_w2048_step1450k_dynamic_online_sweeps_20260807"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"

BATCH_SIZES=(4 6 8 12)
TTT_STEPS=(500 1000 1500 2000 2500 3500 5000)
EVAL_BATCH=128
EVAL_SEED=20260803

cd "$ROOT"

mkdir -p "$RUN_DIR/step1_batch_sweep" "$RUN_DIR/step2_ttt_resolution" "$RUN_DIR/step3_airv_ladder"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Width-2048 Step 1,450,000 Dynamic Online Sweeps (augment_train=true)"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Output Directory:  $RUN_DIR"
echo "=========================================================================="

# --------------------------------------------------------------------------
# Step 1: Batch Size Sweep with Dynamic Online Augmentation (B in {16, 24, 32, 48})
# --------------------------------------------------------------------------
echo "[$(date -Is)] --- STEP 1: Dynamic Online Augmentation Batch Size Sweep (W2048) ---"

for b in "${BATCH_SIZES[@]}"; do
  arm_dir="$RUN_DIR/step1_batch_sweep/batch_${b}"
  mkdir -p "$arm_dir/checkpoints" "$arm_dir/evals_airv8"

  if [[ ! -s "$arm_dir/checkpoints/step_2500" ]]; then
    echo "Fine-tuning Batch Size B=$b up to 2,500 steps with dynamic online augmentations..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
        --output-dir "$arm_dir/checkpoints" --adapt-epochs 2500 --max-steps 2500 \
        --log-every 25 --checkpoint-every 250 --recovery-keep 5 \
        --ema-snapshot-steps 500 1000 1500 2000 2500 --wandb-mode disabled \
        global_batch_size="$b" \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi

  echo "Screening B=$b snapshots at AIRV-8..."
  for s in 500 1000 1500 2000 2500; do
    m_path="$arm_dir/evals_airv8/step_$s/metrics.json"
    if [[ ! -s "$m_path" ]]; then
      env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
          --checkpoint "$arm_dir/checkpoints/step_$s" \
          --output-dir "$arm_dir/evals_airv8" --step "$s" \
          global_batch_size="$EVAL_BATCH" \
          "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
          eval_seed="$EVAL_SEED" \
          evaluators.0.pass_Ks='[1,2,5,8]'
    fi
  done
done

# Extract Winning Batch Size B* under Dynamic Online Augmentations
"$PY" - "$RUN_DIR/step1_batch_sweep" <<'PY_STEP1_SUMMARY'
import json, sys
from pathlib import Path

step1_dir = Path(sys.argv[1])
batch_sizes = [4, 6, 8, 12]
steps = [500, 1000, 1500, 2000, 2500]
rows = []

for b in batch_sizes:
    for s in steps:
        m_file = step1_dir / f"batch_{b}" / "evals_airv8" / f"step_{s}" / "metrics.json"
        if m_file.exists():
            data = json.loads(m_file.read_text())["metrics"]
            rows.append({
                "batch_size": b,
                "ttt_step": s,
                "pass@1": data.get("ARC/arc2_holdout30/pass@1", 0.0),
                "pass@2": data.get("ARC/arc2_holdout30/pass@2", 0.0),
                "pass@8": data.get("ARC/arc2_holdout30/pass@8", 0.0),
                "dense_accuracy": data["all"]["accuracy"],
                "lm_loss": data["all"]["lm_loss"]
            })

winner = max(rows, key=lambda x: (x["pass@2"], x["pass@1"], x["pass@8"], x["dense_accuracy"]))
summary = {"rows": rows, "winner": winner}
(step1_dir / "dynamic_batch_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nStep 1 Dynamic W2048 Winner: Batch Size B* = {winner['batch_size']} at Step {winner['ttt_step']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f})")
PY_STEP1_SUMMARY

BEST_B=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["batch_size"])' "$RUN_DIR/step1_batch_sweep/dynamic_batch_sweep_summary.json")

# --------------------------------------------------------------------------
# Step 2: TTT Snapshot Resolution @ B* with Dynamic Online Augmentations (Steps 500..5000)
# --------------------------------------------------------------------------
echo "[$(date -Is)] --- STEP 2: Dynamic Online Augmentation TTT Step Resolution @ B*=$BEST_B ---"
step2_dir="$RUN_DIR/step2_ttt_resolution/batch_${BEST_B}"
mkdir -p "$step2_dir/checkpoints" "$step2_dir/evals_airv8"

if [[ ! -s "$step2_dir/checkpoints/step_5000" ]]; then
  echo "Fine-tuning up to 5,000 steps with dynamic online augmentations..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$step2_dir/checkpoints" --adapt-epochs 5000 --max-steps 5000 \
      --log-every 25 --checkpoint-every 250 --recovery-keep 7 \
      --ema-snapshot-steps 500 1000 1500 2000 2500 3500 5000 --wandb-mode disabled \
      global_batch_size="$BEST_B" \
      augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

echo "Screening Step 2 TTT snapshots at AIRV-8..."
for s in "${TTT_STEPS[@]}"; do
  m_path="$step2_dir/evals_airv8/step_$s/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$step2_dir/checkpoints/step_$s" \
        --output-dir "$step2_dir/evals_airv8" --step "$s" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug8]" "data_paths_test=[$SUITES_BASE/aug8]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks='[1,2,5,8]'
  fi
done

# Extract Winner TTT Checkpoint S*
"$PY" - "$step2_dir" <<'PY_STEP2_SUMMARY'
import json, sys
from pathlib import Path

s2_dir = Path(sys.argv[1])
steps = [500, 1000, 1500, 2000, 2500, 3500, 5000]
rows = []

for s in steps:
    m_file = s2_dir / "evals_airv8" / f"step_{s}" / "metrics.json"
    if m_file.exists():
        data = json.loads(m_file.read_text())["metrics"]
        rows.append({
            "ttt_step": s,
            "pass@1": data.get("ARC/arc2_holdout30/pass@1", 0.0),
            "pass@2": data.get("ARC/arc2_holdout30/pass@2", 0.0),
            "pass@8": data.get("ARC/arc2_holdout30/pass@8", 0.0),
            "dense_accuracy": data["all"]["accuracy"],
            "lm_loss": data["all"]["lm_loss"]
        })

winner = max(rows, key=lambda x: (x["pass@2"], x["pass@1"], x["pass@8"], x["dense_accuracy"]))
summary = {"rows": rows, "winner": winner}
(s2_dir / "dynamic_step2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"\nStep 2 Dynamic W2048 Winner: TTT Step S* = {winner['ttt_step']} (pass@2={winner['pass@2']:.4f}, pass@1={winner['pass@1']:.4f})")
PY_STEP2_SUMMARY

BEST_S=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["winner"]["ttt_step"])' "$step2_dir/dynamic_step2_summary.json")

# --------------------------------------------------------------------------
# Step 3: AIRV Ladder (8..128) on Dynamic Winner Checkpoint S*
# --------------------------------------------------------------------------
echo "[$(date -Is)] --- STEP 3: AIRV Ladder on Dynamic W2048 Winner Step $BEST_S ---"
for a in 8 16 32 64 128; do
  m_path="$RUN_DIR/step3_airv_ladder/airv${a}/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$step2_dir/checkpoints/step_$BEST_S" \
        --output-dir "$RUN_DIR/step3_airv_ladder/airv${a}" --step "$BEST_S" \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug${a}]" "data_paths_test=[$SUITES_BASE/aug${a}]" \
        eval_seed="$EVAL_SEED" \
        evaluators.0.pass_Ks="[1,2,5,10,${a}]"
  fi
done

echo "=========================================================================="
echo "DRM Width-2048 Step 1,450,000 Dynamic Online Sweeps Complete!"
echo "=========================================================================="
touch "$RUN_DIR/W2048_DYNAMIC_SWEEPS_COMPLETE"
