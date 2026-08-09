#!/usr/bin/env bash
set -euo pipefail

# Self-Ensembling Protocol: Multiple TTT / AIRV runs with different seeds + pooled candidate voting.
# Model: Width-1280 step 775k
# Winning Settings: Batch Size B*=24, TTT Steps S*=5000, AIRV-64

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="/media/jcole75/8T/arc2026-models/drm/w1280_eos1_switchback/step_775000"
TRAIN_DATA="/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300"
SUITE_AUG64="/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites/aug64"

RUN="/media/jcole75/8T/arc2026-runs/drm_w1280_self_ensemble_3seed_20260806"
CONFIG="cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval"

SEEDS=(71001 71002 71003)
EVAL_BATCH=128

cd "$ROOT"

for path in "$PY" "$SOURCE_CHECKPOINT" "$TRAIN_DATA/eval_suite_manifest.json" "$SUITE_AUG64/eval_suite_manifest.json"; do
  [[ -s "$path" || -f "$path" ]]
done

mkdir -p "$RUN"
exec > >(tee -a "$RUN/run.log") 2>&1

echo "=========================================================================="
echo "Starting DRM Width-1280 3-Seed Self-Ensembling Suite (B*=24, S*=5000, AIRV-64)"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Output Directory:  $RUN"
echo "=========================================================================="

DIAGNOSTIC_ARGS=()

for idx in "${!SEEDS[@]}"; do
  seed="${SEEDS[$idx]}"
  run_num=$((idx + 1))
  run_dir="$RUN/seed_${seed}"
  mkdir -p "$run_dir/checkpoints" "$run_dir/eval"

  echo "--------------------------------------------------------------------------"
  echo "Executing TTT & AIRV-64 Run $run_num / ${#SEEDS[@]} (Seed $seed)"
  echo "--------------------------------------------------------------------------"

  # Step 1: TTT Adaptation for Seed
  if [[ ! -s "$run_dir/checkpoints/step_5000" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
        --output-dir "$run_dir/checkpoints" --adapt-epochs 5000 --max-steps 5000 \
        --log-every 25 --checkpoint-every 5000 --recovery-keep 1 \
        --ema-snapshot-steps 5000 --wandb-mode disabled \
        seed="$seed" global_batch_size=24 \
        augment_train=true augment_dihedral=true augment_color=true augment_translate=true
  fi

  # Step 2: AIRV-64 Evaluation for Seed
  m_path="$run_dir/eval/step_5000/metrics.json"
  diag_path="$run_dir/eval/step_5000/evaluators/ARC/candidate_diagnostics.json"

  if [[ ! -s "$m_path" ]]; then
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$run_dir/checkpoints/step_5000" \
        --output-dir "$run_dir/eval" --step 5000 \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITE_AUG64]" "data_paths_test=[$SUITE_AUG64]" \
        eval_seed="$seed" \
        evaluators.0.pass_Ks='[1,2,5,10,64]'
  fi

  DIAGNOSTIC_ARGS+=("--input" "seed_${seed}=${diag_path}")
done

# Step 3: Candidate Pool Aggregation & Self-Ensemble Majority Voting
echo "=========================================================================="
echo "Running Multi-Seed Self-Ensemble Majority Voting Aggregation"
echo "=========================================================================="

"$PY" -u scripts/summarize_pooled_arc_candidates.py "${DIAGNOSTIC_ARGS[@]}" \
  --output-json "$RUN/self_ensemble_summary.json"

echo "=========================================================================="
echo "DRM Width-1280 3-Seed Self-Ensembling Suite Complete"
echo "=========================================================================="
touch "$RUN/SELF_ENSEMBLE_COMPLETE"
