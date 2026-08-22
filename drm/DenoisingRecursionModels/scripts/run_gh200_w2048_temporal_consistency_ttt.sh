#!/usr/bin/env bash
set -euo pipefail

# Bounded categorical temporal-consistency screen. This is TD-inspired but not
# a paper-faithful Gaussian posterior-mean objective; see the experiment note.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_slim_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_support_calibrated_airv_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_temporal_consistency_ttt_20260809}"
SOURCE="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
TTT_STEPS="${DRM_TD_TTT_STEPS:-500}"
TTT_BATCH="${DRM_TD_TTT_BATCH:-12}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
ARMS=(control td001 td005)
HORIZONS=(8 16)

test "$TTT_STEPS" -eq 500 || {
  echo "prespecified temporal-consistency screen requires 500 steps" >&2
  exit 1
}
mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/SUPPORT_CALIBRATED_AIRV_COMPLETE"; do
  echo "[$(date -Is)] waiting for support-calibrated AIRV predecessor"
  sleep 60
done

for path in "$SOURCE" "$TRAIN_DATA/train/dataset.json" \
  "$SUITES/aug32/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_temporal_consistency_pretrain.py \
    tests/test_drm_rl.py tests/test_route_loop.py \
    -k 'temporal_consistency or internal_training_logits'
  "$PY" -m py_compile pretrain.py models/drm_rl.py models/losses.py
  bash -n scripts/run_gh200_w2048_temporal_consistency_ttt.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
source_checkpoint=$SOURCE
source_pretraining_step=1600000
source_ttt_step=5000
training_data=$TRAIN_DATA
training_split=support only
query_labels_used_for_training=false
dynamic_online_augmentation=true
ttt_steps=$TTT_STEPS
ttt_batch=$TTT_BATCH
optimizer=adam_atan2
lr=1e-4 constant
warmup_steps=0
arms=${ARMS[*]}
temporal_coefficients=0,0.01,0.05
temporal_stride_steps=1
temporal_temperature=1
teacher=same-step stop-gradient, matched RNG
paper_fidelity=TD-inspired categorical analogue; not Gaussian posterior-mean TD
airv_views=32
inference_horizons=${HORIZONS[*]}
eval_seed=$EVAL_SEED
paper=https://arxiv.org/abs/2606.15048
EOF

weight_for_arm() {
  case "$1" in
    control) echo 0 ;;
    td001) echo 0.01 ;;
    td005) echo 0.05 ;;
    *) return 1 ;;
  esac
}

train_arm() {
  local arm="$1" weight out report checkpoint
  weight="$(weight_for_arm "$arm")"
  out="$RUN_ROOT/arms/$arm/checkpoints"
  report="$out/finetune_report.json"
  checkpoint="$out/step_$TTT_STEPS"
  if test -s "$checkpoint" && test -s "$report"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" --output-dir "$out" \
      --adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS" \
      --log-every 10 --checkpoint-every 250 --recovery-keep 2 \
      --ema-snapshot-steps 250 500 --ema-rate 0.99 \
      --wandb-mode online --wandb-project arc2026-drm-temporal-consistency \
      --wandb-run-name "drm_w2048_${arm}_ttt500_airv32_h8_h16_20260809" \
      --wandb-run-id "drm-w2048-${arm}-ttt500-20260809" \
      global_batch_size="$TTT_BATCH" optimizer=adam_atan2 \
      lr=1e-4 lr_min_ratio=1.0 lr_warmup_steps=0 \
      augment_train=true augment_dihedral=true augment_color=true \
      augment_translate=true temporal_consistency_weight="$weight" \
      temporal_consistency_stride_steps=1 \
      temporal_consistency_temperature=1.0
  test -s "$checkpoint" && test -s "$report"
}

validate_arm() {
  local arm="$1" weight report
  weight="$(weight_for_arm "$arm")"
  report="$RUN_ROOT/arms/$arm/checkpoints/finetune_report.json"
  "$PY" - "$report" "$SOURCE" "$weight" <<'PY_GUARD'
import json,sys
r=json.load(open(sys.argv[1])); cfg=r['adaptation']['config']
assert str(r['source']['checkpoint'])==sys.argv[2]
assert cfg['global_batch_size']==12 and cfg['optimizer']=='adam_atan2'
assert cfg['lr']==1e-4 and cfg['lr_min_ratio']==1 and cfg['lr_warmup_steps']==0
assert cfg['temporal_consistency_weight']==float(sys.argv[3])
assert cfg['temporal_consistency_stride_steps']==1
assert cfg['temporal_consistency_temperature']==1
for key in ('augment_train','augment_dihedral','augment_color','augment_translate'):
    assert cfg[key] is True,(key,cfg[key])
PY_GUARD
}

evaluate_checkpoint_arm() {
  local arm="$1" horizon="$2" checkpoint out metrics
  checkpoint="$RUN_ROOT/arms/$arm/checkpoints/step_$TTT_STEPS"
  out="$RUN_ROOT/evals/$arm/horizon$horizon/airv32"
  metrics="$out/step_$TTT_STEPS/metrics.json"
  if test -s "$metrics"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$TTT_STEPS" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug32]" \
      "data_paths_test=[$SUITES/aug32]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps="$horizon" \
      arch.diffusion_inference_confidence_masking=false \
      'evaluators.0.pass_Ks=[1,2,5,10,32]'
  test -s "$metrics"
}

# Fail early on the actual model, loss head, optimizer, and CUDA path before
# committing to the three-arm screen.
if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke/checkpoints"
  mkdir -p "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u finetune_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --adapt-epochs 1 --max-steps 1 --log-every 1 --checkpoint-every 1 \
      --recovery-keep 1 --ema-snapshot-steps 1 --ema-rate 0.99 \
      --wandb-mode disabled global_batch_size=2 optimizer=adam_atan2 \
      lr=1e-4 lr_min_ratio=1.0 lr_warmup_steps=0 augment_train=true \
      augment_dihedral=true augment_color=true augment_translate=true \
      temporal_consistency_weight=0.01 temporal_consistency_stride_steps=1 \
      temporal_consistency_temperature=1.0
  test -s "$smoke/step_1"
  "$PY" - "$smoke/finetune_report.json" <<'PY_SMOKE'
import json,sys
report=json.load(open(sys.argv[1]))
row=report['adaptation']['last_train_metrics']
for key in ('train/temporal_consistency_kl','train/temporal_consistency_weight'):
    assert key in row,key
assert row['train/temporal_consistency_weight'] > 0
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  train_arm "$arm"
  validate_arm "$arm"
  for horizon in "${HORIZONS[@]}"; do
    evaluate_checkpoint_arm "$arm" "$horizon"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for p in sorted((root/'evals').glob('*/horizon*/airv32/step_500/metrics.json')):
    m=json.loads(p.read_text())['metrics']; arm=p.parents[3].name
    horizon=int(p.parents[2].name.removeprefix('horizon'))
    rows.append({'arm':arm,'horizon':horizon,
      **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
      'cell_accuracy':m['all']['accuracy'],
      'shape_accuracy':m['all'].get('shape_accuracy')})
summary={'protocol':'categorical temporal consistency TTT screen',
 'paper_fidelity':'TD-inspired; same-step detached categorical teacher',
 'rows':rows}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/TEMPORAL_CONSISTENCY_TTT_COMPLETE"
echo "[$(date -Is)] temporal-consistency TTT screen complete"
