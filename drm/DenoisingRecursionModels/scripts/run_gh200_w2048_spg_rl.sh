#!/usr/bin/env bash
set -euo pipefail

# Sandwiched Policy Gradient (arXiv:2510.09541) adapted to categorical ARC
# canvases. This isolates the negative-advantage bound while matching every
# other training and evaluation setting across arms.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_spg_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_dtm_rl_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_spg_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=100
PROMPT_BATCH=8
GROUP_SIZE=4
AUGMENTATION_VIEWS=2
MASK_SAMPLES=4
EUBO_BETA=1.5
RL_LR=1e-5
RL_SEED=825101
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(50 100)
ARMS=(elbo mix eubo)

declare -A MIXTURE_WEIGHT=([elbo]=0 [mix]=0.5 [eubo]=1)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/DTM_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for phasewise DTM predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/SPG_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py -k spg
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_spg_rl.sh
  touch "$RUN_ROOT/SPG_PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
print(h.hexdigest())
PY_SHA
)"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
paper=https://arxiv.org/abs/2510.09541
official_code=https://github.com/facebookresearch/SPG
protocol=sandwiched final-grid diffusion policy gradient
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=${ARMS[*]}
negative_eubo_mixture_weights=0 0.5 1
positive_bound=ELBO for every arm
eubo_beta=$EUBO_BETA
uniform_forward_mask_samples=$MASK_SAMPLES
mask_probability=exact scheduler Bernoulli probability
time_weight=normalized exact discrete cosine-schedule increment
spatial_adaptation=uniform canvas masks instead of autoregressive text blocks
gradient_replay=exact first-order two-pass replay for bounded memory
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
sft_coefficient=0.25 matched support anchor
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
confirmation=random and confidence AIRV128 for selected checkpoint
eval_seed=$EVAL_SEED
EOF

validate_checkpoint() {
  local arm="$1" checkpoint="$2" step="$3" weight="${MIXTURE_WEIGHT[$1]}"
  test -s "$checkpoint" && test -s "$RUN_ROOT/$arm/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/$arm/rl_run.json" "$SOURCE_CHECKPOINT" \
    "$step" "$RL_STEPS" "$weight" "$EUBO_BETA" "$MASK_SAMPLES" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,weight,beta,samples=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='SPG sandwiched terminal-grid diffusion policy optimization'
assert m['token_objective']=='spg' and int(m['policy_epochs'])==1
assert float(m['spg_mixture_weight'])==float(weight)
assert float(m['spg_eubo_beta'])==float(beta)
assert int(m['udm_mask_samples'])==int(samples)
assert m['udm_timestep_region']=='uniform'
assert m['spg_mask_probability']=='exact_scheduler_bernoulli_probability'
assert m['spg_time_weight']=='normalized_discrete_mask_schedule_increment'
assert float(m['position_coef'])==0 and float(m['entropy_coef'])==0
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
PY_VALIDATE
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); m=x['metrics']
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'ARC/arc2_holdout30/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local arm="$1" remasking="$2" views="$3" checkpoint="$4" step="$5"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$arm/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/SPG_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke_mix"
  if test -e "$smoke/rl_run.json" && ! test -s "$smoke/step_1"; then
    echo "incomplete SPG smoke exists; refusing overwrite: $smoke" >&2; exit 1
  fi
  if ! test -s "$smoke/step_1"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name spg_width2048_smoke --steps 1 --prompt-batch-size 2 \
      --group-size 2 --augmentation-views 1 --token-objective spg \
      --udm-mask-samples 2 --udm-timestep-region uniform \
      --spg-eubo-beta "$EUBO_BETA" --spg-mixture-weight 0.5 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
for key in ('spg_loss','spg_elbo_score','spg_eubo_score','spg_token_coverage'):
    assert key in rows[0]
PY_SMOKE
  touch "$RUN_ROOT/SPG_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  mkdir -p "$RUN_ROOT/$arm"
  if ! validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
    if test -e "$RUN_ROOT/$arm/rl_run.json"; then
      echo "incomplete SPG arm exists; refusing overwrite: $arm" >&2; exit 1
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/$arm" \
        --run-name "drm_w2048_ttt5k_spg_${arm}_g4_v2_b8_s100_seed825101" \
        --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
        --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
        --augmentation-view-mode full --token-objective spg \
        --udm-mask-samples "$MASK_SAMPLES" --udm-timestep-region uniform \
        --spg-eubo-beta "$EUBO_BETA" \
        --spg-mixture-weight "${MIXTURE_WEIGHT[$arm]}" \
        --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
        --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
        --checkpoint-interval 50 --checkpoint-keep 2 --max-grad-norm 1.0 \
        --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$step" "$step"
    evaluate_one "$arm" random 32 "$RUN_ROOT/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm in ('elbo','mix','eubo'):
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={'protocol':'SPG negative-bound screen','selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell','rows':rows,'winner':winner}
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/$WINNER_ARM/step_$WINNER_STEP"
evaluate_one "$WINNER_ARM" random 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

touch "$RUN_ROOT/SPG_RL_COMPLETE"
echo "[$(date -Is)] SPG complete winner=$WINNER_ARM step=$WINNER_STEP"
