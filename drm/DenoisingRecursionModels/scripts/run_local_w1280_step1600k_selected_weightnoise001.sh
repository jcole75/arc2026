#!/usr/bin/env bash
set -Eeuo pipefail

# Conditional matched follow-up to the clean W1280 Adam-Atan2 anchor.  It waits
# for the clean 2.5k-vs-3.5k horizon screen, resets to the immutable pretraining
# checkpoint, and changes only coherent recurrent weight noise during TTT and
# fixed recurrent parameter noise during evaluation.

ROOT="${DRM_ROOT:-/home/jcole75/arc2026/drm/DenoisingRecursionModels}"
PY="${DRM_PYTHON:-/home/jcole75/arc2026/.venv/bin/python}"
EXT="${DRM_EXTERNAL_ROOT:-/media/jcole75/8T}"
SOURCE="${DRM_SOURCE_CHECKPOINT:-$EXT/arc2026-models/drm/w1280_eos1_switchback/step_1600000}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$EXT/arc2026-data/drm/arc2_holdout30_aug300}"
SUITES="${DRM_SUITES_BASE:-$EXT/arc2026-runs/drm_w2048_edit_elastic_step1025000_adamatan2_50kex_airv300_20260802/airv_count_sweep_seed20260803/suites}"
PARENT="${DRM_HORIZON_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_proven_horizon_20260813}"
READOUT="${DRM_VIEW_PRODUCT_RUN:-$EXT/arc2026-runs/drm_w1280_step1600k_selected_view_product_20260813}"
RUN="${DRM_RUN_ROOT:-$EXT/arc2026-runs/drm_w1280_step1600k_selected_weightnoise001_20260813}"
CONFIG=cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc2_eval
SOLUTIONS=/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"
test -x "$PY" && test -s "$SOURCE" && test -s "$SOLUTIONS"
mkdir -p "$RUN/checkpoints" "$RUN/airv_ladder"
exec 9>"$RUN/launcher.lock"
flock -n 9 || exit 0
exec > >(tee -a "$RUN/run.log") 2>&1
while ! test -f "$READOUT/COMPLETE"; do sleep 30; done
test -s "$PARENT/selection.json"

steps="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner_step"])' "$PARENT/selection.json")"
case "$steps" in 2500|3500) ;; *) echo "invalid selected horizon: $steps" >&2; exit 1;; esac
# Preserve the historical schedule fractions: start annealing at 6/7 of the
# selected horizon and finish at 8/7, so the selected EMA endpoint sees 0.5x.
anneal_start=$(( (steps * 6 + 3) / 7 ))
anneal_end=$(( (steps * 8 + 3) / 7 ))

cd "$ROOT"
export PYTHONPATH="$ROOT" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ! test -s "$RUN/checkpoints/step_$steps"; then
  env DISABLE_COMPILE=1 "$PY" -u finetune_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$SOURCE" --data-path "$TRAIN_DATA" \
    --output-dir "$RUN/checkpoints" --adapt-epochs "$steps" --max-steps "$steps" \
    --log-every 25 --checkpoint-every 500 --recovery-keep 3 \
    --ema-snapshot-steps "$steps" --ema-rate 0.999 --wandb-mode disabled \
    global_batch_size=32 seed=0 optimizer=adam_atan2 lr=6e-5 \
    lr_warmup_steps=500 lr_min_ratio=0.1 weight_decay=0.1 \
    support_aux_loss=none support_aux_weight=0.0 \
    augment_train=true augment_dihedral=true augment_color=true augment_translate=true \
    ++arch.training_recurrent_weight_noise_relative_std=0.001 \
    ++arch.training_recurrent_weight_noise_warmup_steps=100 \
    ++arch.training_recurrent_weight_noise_anneal_start_step="$anneal_start" \
    ++arch.training_recurrent_weight_noise_anneal_end_step="$anneal_end"
fi

for a in 8 32 64 128; do
  out="$RUN/airv_ladder/airv$a"
  test -s "$out/step_${steps}/metrics.json" && continue
  case "$a" in
    8) pass_ks='[1,2,5,8]' ;;
    32) pass_ks='[1,2,5,8,16,32]' ;;
    64) pass_ks='[1,2,5,8,16,32,64]' ;;
    128) pass_ks='[1,2,5,8,16,32,64,128]' ;;
  esac
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$CONFIG" --checkpoint "$RUN/checkpoints/step_$steps" \
    --output-dir "$out" --step "$steps" --parameter-noise-relative-std 0.001 \
    --parameter-noise-seed 20260803 global_batch_size=128 \
    "data_paths=[$SUITES/aug$a]" "data_paths_test=[$SUITES/aug$a]" \
    eval_seed=20260803 "evaluators.0.pass_Ks=$pass_ks"
done

"$PY" - "$RUN" "$SOLUTIONS" "$steps" "$anneal_start" "$anneal_end" <<'PY'
import json,sys
from pathlib import Path
from kaggle_drm_runner import score_submission
run=Path(sys.argv[1]); sol=json.load(open(sys.argv[2])); steps=int(sys.argv[3])
rows=[]
for a in (8,32,64,128):
    root=run/f'airv_ladder/airv{a}/step_{steps}'
    sub={k.split('::')[-1]:v for k,v in json.load(open(root/'evaluators/ARC/submission.json')).items()}
    score=score_submission(sub,sol)
    rows.append({'airv':a,'direct_50_query_pass@1':score['attempt_1_query_accuracy'],
                 'direct_50_query_pass@2':score['top_2_query_accuracy'],
                 'hits@1':score['attempt_1_query_hits'],'hits@2':score['top_2_query_hits'],
                 'metrics_path':str(root/'metrics.json')})
payload={'status':'complete','source_checkpoint':str(run/'checkpoints'/f'step_{steps}'),
 'selected_clean_horizon':steps,'ttt_examples':steps*32,
 'optimizer':'adam_atan2','lr_peak':6e-5,'warmup_steps':500,'ema':0.999,
 'training_recurrent_weight_noise':{'relative_rms':0.001,'warmup_steps':100,
   'anneal_start_step':int(sys.argv[4]),'anneal_end_step':int(sys.argv[5]),
   'selected_endpoint_scale':0.5},
 'inference_parameter_noise':{'relative_rms':0.001,'seed':20260803},'rows':rows}
(run/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY
touch "$RUN/COMPLETE"
echo "[$(date -Is)] W1280 selected-horizon paired weight-noise follow-up complete"
