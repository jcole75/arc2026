#!/usr/bin/env bash
set -euo pipefail

# Width-2048 Step 1,525,000 Milestone Evaluation with Winning Dynamic Settings
# Settings: Batch Size B*=12, TTT Steps S*=3500, augment_train=true, AIRV Ladder (8..128)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-/home/jcole75/arc2026/.venv/bin/python}"
SOURCE_CHECKPOINT="${DRM_SOURCE_CHECKPOINT:-/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic/step_1525000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-/media/jcole75/8T/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES_BASE="${DRM_SUITES_BASE:-/media/jcole75/8T/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"

RUN_DIR="${DRM_RUN_DIR:-/media/jcole75/8T/arc2026-runs/drm_w2048_step1525k_dynamic_eval_20260807}"
CONFIG="cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval"

cd "$ROOT"

mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/airv_ladder"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

echo "augmentation_protocol=on_the_fly_per_batch"
echo "augmentation_flags=dihedral,color,translate"

echo "=========================================================================="
echo "Starting DRM Width-2048 Step 1.525M Evaluation (B*=12, S*=3500, AIRV-8..128)"
echo "Source Checkpoint: $SOURCE_CHECKPOINT"
echo "Output Directory:  $RUN_DIR"
echo "=========================================================================="

# Step 1: Dynamic TTT Adaptation to 3,500 Steps
if [[ ! -s "$RUN_DIR/checkpoints/step_3500" ]]; then
  echo "[$(date -Is)] Running TTT fine-tuning (3,500 steps, B=12) with dynamic online augmentations..."
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_DIR/checkpoints" --adapt-epochs 3500 --max-steps 3500 \
      --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps 2500 3500 --wandb-mode disabled \
      global_batch_size=12 \
      augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

# Guard against silently falling back to the finite stored-view replay that
# motivated this dynamic rerun.  The finetune report is the authoritative
# composed config, so fail before evaluation if online augmentation was not
# actually enabled.
"$PY" - "$RUN_DIR/checkpoints/finetune_report.json" <<'PY_AUG_GUARD'
import json, sys
report = json.loads(open(sys.argv[1]).read())
cfg = report["adaptation"]["config"]
assert cfg.get("augment_train") is True, cfg.get("augment_train")
assert cfg.get("augment_dihedral") is True, cfg.get("augment_dihedral")
assert cfg.get("augment_color") is True, cfg.get("augment_color")
assert cfg.get("augment_translate") is True, cfg.get("augment_translate")
print("verified online augmentation flags in composed config")
PY_AUG_GUARD

# Step 2: AIRV Ladder Evaluation (8..128) on Winner Step 3500
echo "[$(date -Is)] Running AIRV Ladder on step_3500..."
for a in 8 16 32 64 128; do
  m_path="$RUN_DIR/airv_ladder/airv${a}/step_3500/metrics.json"
  if [[ ! -s "$m_path" ]]; then
    echo "  Evaluating AIRV-$a..."
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$RUN_DIR/checkpoints/step_3500" \
        --output-dir "$RUN_DIR/airv_ladder/airv${a}" --step 3500 \
        global_batch_size=128 \
        "data_paths=[$SUITES_BASE/aug${a}]" "data_paths_test=[$SUITES_BASE/aug${a}]" \
        eval_seed=20260803 \
        evaluators.0.pass_Ks="[1,2,5,10,${a}]"
  fi
done

echo "=========================================================================="
echo "DRM Width-2048 Step 1.525M Evaluation Complete!"
echo "=========================================================================="
touch "$RUN_DIR/W2048_STEP1525K_EVAL_COMPLETE"
