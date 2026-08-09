#!/usr/bin/env bash
set -euo pipefail

ROOT=/lambda/nfs/east-3/arc2026-drm/repo_w2048_edit_elastic_headtohead_20260801
PY=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
SOURCE=/lambda/nfs/east-3/arc2026-drm/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/step_1600000
TRAIN_DATA=/lambda/nfs/east-3/arc2026-drm/data/arc2_holdout30_aug0_seed626262
RUN_ROOT=/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808
SUITES_BASE=$RUN_ROOT/suites
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
OUT=$RUN_ROOT/selected/selected_ttt10000
TTT_BATCH=16
EVAL_BATCH=192
EVAL_SEED=20260808

cd "$ROOT"
test -s "$OUT/checkpoints/step_10000"
test -s "$OUT/checkpoints/training_state_step_10000.pt"
exec > >(tee -a "$RUN_ROOT/resume25k.log") 2>&1

if test ! -s "$OUT/checkpoints/step_25000"; then
  echo "[$(date -Is)] resuming selected trajectory from step 10000 to 25000"
  env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
      --output-dir "$OUT/checkpoints" --adapt-epochs 25000 --max-steps 25000 \
      --resume --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
      --ema-snapshot-steps 5000 10000 25000 --ema-rate 0.99 --wandb-mode disabled \
      global_batch_size="$TTT_BATCH" lr=3e-5 lr_min_ratio=1.0 lr_warmup_steps=400 \
      augment_train=true augment_dihedral=true augment_color=true augment_translate=true
fi

"$PY" - "$OUT/checkpoints/finetune_report.json" <<'PY_GUARD'
import json, sys
cfg=json.load(open(sys.argv[1]))["adaptation"]["config"]
assert cfg.get("augment_train") is True
assert cfg.get("augment_dihedral") is True
assert cfg.get("augment_color") is True
assert cfg.get("augment_translate") is True
print("verified resumed dynamic online augmentation flags")
PY_GUARD

for views in 8 16 32 64 128; do
  eval_out="$RUN_ROOT/selected/evals/selected_ttt25000/airv${views}"
  if test ! -s "$eval_out/step_25000/metrics.json"; then
    mkdir -p "$eval_out"
    echo "[$(date -Is)] AIRV-${views} step=25000"
    env DISABLE_COMPILE=1 PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
        --checkpoint "$OUT/checkpoints/step_25000" --output-dir "$eval_out" --step 25000 \
        global_batch_size="$EVAL_BATCH" \
        "data_paths=[$SUITES_BASE/aug${views}]" "data_paths_test=[$SUITES_BASE/aug${views}]" \
        eval_seed="$EVAL_SEED" evaluators.0.pass_Ks="[1,2,5,10,${views}]"
  fi
done

touch "$RUN_ROOT/DYNAMIC_SELECTED_SWEEP_COMPLETE"
echo "[$(date -Is)] resumed 25k trajectory and AIRV ladder complete"
