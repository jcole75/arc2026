#!/usr/bin/env bash
set -euo pipefail

# Matched generation-order control inspired by arXiv:2607.08056.  Replace the
# handcrafted logit-summary scheduler inputs with frozen final DRM cell states;
# keep source, action semantics, reward, optimizer, group, and seed fixed.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_latent_upm_scheduler_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
UNIFORM_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809"
REMEDI_SCHEDULER_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_scheduler_rl_20260810"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_latent_upm_scheduler_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
STEPS="${DRM_LATENT_UPM_STEPS:-500}"
PROMPT_BATCH="${DRM_LATENT_UPM_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_LATENT_UPM_GROUP_SIZE:-8}"
LR="${DRM_LATENT_UPM_LR:-3e-5}"
BOUNDARY_REWARD_COEF="${DRM_LATENT_UPM_BOUNDARY_REWARD_COEF:-0.5}"
SEED="${DRM_LATENT_UPM_SEED:-820091}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(100 250 500)

test "$STEPS" -eq 500
test "$BOUNDARY_REWARD_COEF" = 0.5
mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

# The RemeDi branch always writes a terminal complete/skip marker.  Waiting on
# it keeps this new arm strictly behind the already serialized research queue.
while ! test -f "$REMEDI_SCHEDULER_RUN/REMEDI_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for serialized RemeDi scheduler terminal marker"
  sleep 60
done
while ! test -f "$UNIFORM_RUN/REVOCABLE_SCHEDULER_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched summary-feature scheduler control"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$UNIFORM_RUN/winner.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py \
    tests/test_revocable_scheduler_training.py tests/test_route_loop.py \
    -k 'latent_upm or latent_scheduler'
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py \
    train_revocable_scheduler.py evaluate_checkpoint.py
  bash -n scripts/run_gh200_w2048_latent_upm_scheduler_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
UNIFORM_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["scheduler_step"])' "$UNIFORM_RUN/winner.json")"
UNIFORM_CHECKPOINT="$UNIFORM_RUN/arm/revocable_scheduler_step_$UNIFORM_STEP.pt"
test -s "$UNIFORM_CHECKPOINT"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2607.08056
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
paper_transfer=final frozen cell hidden states plus mask/time into Plackett-Luce generation-order controller
intentional_deviation=retain DRM revocable action semantics to isolate feature representation
solver_update=none; exact source DRM frozen
training_split=support-derived train only; dynamic online complete augmentations
query_labels_loaded_for_training=false
latent_hidden_width=2048
controller_features=2048 frozen final cell state plus mask time row column
reward=terminal ARC verifier plus $BOUNDARY_REWARD_COEF x retained-cell boundary correctness
scheduler_steps=$STEPS
scheduler_prompt_batch=$PROMPT_BATCH
scheduler_group_size=$GROUP_SIZE
scheduler_learning_rate=$LR cosine; warmup 100; minimum ratio 0.1
scheduler_optimizer=AdamW beta2 0.99 weight_decay 0.1 max_grad_norm 0.2
scheduler_policy_epochs=2
scheduler_ppo_clip=0.5
matched_uniform_scheduler_step=$UNIFORM_STEP
milestones=100 250 500
selection=AIRV32 NFE16 pass@2 then pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
EOF

checkpoint_valid() {
  local path="$1" step="$2" expected_group="${3:-8}"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_SHA" "$step" "$expected_group" \
    "$BOUNDARY_REWARD_COEF" <<'PY_CHECKPOINT'
import math,sys,torch
x=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert x['schema_version']==1
assert x['policy_semantics']=='revocable_latent_upm_ordered_prefix_v1'
assert x['source_checkpoint_sha256']==sys.argv[2]
assert int(x['training_step'])==int(sys.argv[3])
assert x['feature_schema']==['frozen_final_decode_hidden','current_mask_bit',
    'normalized_time','row_coordinate','column_coordinate']
cfg=x['scheduler_config']; train=x['training_config']
assert cfg['input_dim']==2052 and cfg['latent_hidden_dim']==2048
assert cfg['feature_mode']=='latent_upm'
assert train['algorithm']=='frozen_drm_latent_upm_scheduler_grpo'
assert train['group_size']==int(sys.argv[4])
assert train['advantage_normalization']=='center'
assert math.isclose(float(train['boundary_reward_coef']),float(sys.argv[5]))
PY_CHECKPOINT
}

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  rm -rf "$RUN_ROOT/smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_revocable_scheduler.py --feature-mode latent_upm \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/smoke" \
      --run-name drm_w2048_latent_upm_scheduler_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 1 --policy-epochs 2 --ppo-clip 0.5 \
      --advantage-normalization center --adam-beta2 0.99 --weight-decay 0.1 \
      --max-grad-norm 0.2 --entropy-coef 0 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 1 --checkpoint-keep 1 --seed "$SEED" \
      --disable-compile --wandb-mode disabled
  checkpoint_valid "$RUN_ROOT/smoke/revocable_scheduler_step_1.pt" 1 2
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

if ! checkpoint_valid "$RUN_ROOT/arm/revocable_scheduler_step_500.pt" 500 \
  2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/scheduler_run.json" || {
    echo "incomplete latent UPM arm exists; refusing overwrite" >&2
    exit 1
  }
  mkdir -p "$RUN_ROOT/arm"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_revocable_scheduler.py --feature-mode latent_upm \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name drm_w2048_latent_upm_scheduler_500 --steps "$STEPS" \
      --prompt-batch-size "$PROMPT_BATCH" --group-size "$GROUP_SIZE" \
      --hidden-size 128 --num-heads 2 --num-layers 1 --feedforward-size 512 \
      --learning-rate "$LR" --warmup-steps 100 --min-lr-ratio 0.1 \
      --policy-epochs 2 --ppo-clip 0.5 --entropy-coef 0 \
      --advantage-normalization center --adam-beta2 0.99 --weight-decay 0.1 \
      --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 50 --checkpoint-keep 12 --max-grad-norm 0.2 \
      --seed "$SEED" --disable-compile --wandb-mode online
fi
for step in "${MILESTONES[@]}"; do
  checkpoint_valid "$RUN_ROOT/arm/revocable_scheduler_step_$step.pt" "$step"
done

metrics_valid() {
  local path="$1" mode="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_CHECKPOINT" "$mode" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
mode=sys.argv[3]; views=int(sys.argv[4]); group='ARC/arc2_holdout30'; m=x['metrics']
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
s=x['benchmark']['revocable_scheduler']
assert bool(s['enabled'])==(mode in {'uniform','latent'})
if mode=='latent':
    assert s['policy_semantics']=='revocable_latent_upm_ordered_prefix_v1'
PY_METRICS
}

evaluate_one() {
  local mode="$1" tag="$2" views="$3" scheduler_path="${4:-}"
  local out="$RUN_ROOT/evals/$tag/airv$views/step_5000"
  local metrics="$out/metrics.json"
  if metrics_valid "$metrics" "$mode" "$views"; then return; fi
  mkdir -p "$(dirname "$out")"
  local scheduler_args=()
  if test "$mode" = uniform || test "$mode" = latent; then
    scheduler_args=(--revocable-scheduler-checkpoint "$scheduler_path")
  fi
  local confidence=false
  test "$mode" = confidence && confidence=true
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$(dirname "$out")" \
      --step 5000 "${scheduler_args[@]}" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" "data_paths_test=[$SUITES/aug$views]" \
      eval_seed="$EVAL_SEED" arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$mode" "$views"
}

evaluate_one random random 32
evaluate_one confidence confidence 32
evaluate_one uniform uniform_scheduler 32 "$UNIFORM_CHECKPOINT"
for step in "${MILESTONES[@]}"; do
  evaluate_one latent "latent_step$step" 32 \
    "$RUN_ROOT/arm/revocable_scheduler_step_$step.pt"
done

"$PY" - "$RUN_ROOT" "${MILESTONES[*]}" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); steps=[int(x) for x in sys.argv[2].split()]
group='ARC/arc2_holdout30'
def row(tag,kind,step=None,views=32):
    p=root/f'evals/{tag}/airv{views}/step_5000/metrics.json'
    x=json.loads(p.read_text()); m=x['metrics']
    return {'arm':tag,'kind':kind,'scheduler_step':step,
            **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,views)},
            'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(p)}
controls=[row('random','control'),row('confidence','control'),
          row('uniform_scheduler','control')]
latent=[row(f'latent_step{s}','latent',s) for s in steps]
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],
              r['cell_accuracy'],-int(r['scheduler_step'] or 0))
winner=max(latent,key=key); baseline=max(controls,key=key)
payload={'selection':'pass@2,p1,p5,p10,cell; earliest latent step breaks ties',
         'controls':controls,'latent_milestones':latent,'winner':winner,
         'best_control':baseline,'promote':key(winner)>key(baseline),
         'causal_question':'Do frozen final hidden states improve the matched generation-order controller?'}
(root/'winner.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SELECT

PROMOTE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promote"]))' "$RUN_ROOT/winner.json")"
if test "$PROMOTE" -eq 1; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
  BEST_CONTROL="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_control"]["arm"])' "$RUN_ROOT/winner.json")"
  evaluate_one latent latent_winner 128 \
    "$RUN_ROOT/arm/revocable_scheduler_step_$WINNER_STEP.pt"
  case "$BEST_CONTROL" in
    uniform_scheduler) evaluate_one uniform baseline_winner 128 "$UNIFORM_CHECKPOINT" ;;
    random|confidence) evaluate_one "$BEST_CONTROL" baseline_winner 128 ;;
    *) echo "unknown latent UPM baseline $BEST_CONTROL" >&2; exit 1 ;;
  esac
fi

"$PY" - "$RUN_ROOT" "$PROMOTE" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); promote=bool(int(sys.argv[2]))
summary={'paper':'Reinforcing the Generation Order of Multimodal Masked Diffusion Models',
         'protocol':'frozen DRM hidden-state UPM; scheduler-only GRPO',
         'source_checkpoint_update':False,'query_labels_used_for_training':False,
         'airv32_selection':json.loads((root/'winner.json').read_text()),
         'airv128_confirmation_triggered':promote}
if promote:
    summary['airv128_metrics']={tag:json.loads((root/f'evals/{tag}/airv128/step_5000/metrics.json').read_text()) for tag in ('latent_winner','baseline_winner')}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/LATENT_UPM_SCHEDULER_RL_COMPLETE"
echo "[$(date -Is)] latent UPM generation-order scheduler complete"
