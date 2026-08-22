#!/usr/bin/env bash
set -euo pipefail

# Conditional second stage for the RemeDi screen.  The validated dense
# correctness head supplies a stopped Plackett-Luce prior; GRPO trains only a
# zero-initialized residual scheduler around the frozen source DRM.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_remedi_scheduler_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
REMEDI_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_confidence_20260810"
UNIFORM_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_revocable_scheduler_rl_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_remedi_scheduler_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
STEPS="${DRM_REMEDI_SCHEDULER_STEPS:-500}"
PROMPT_BATCH="${DRM_REMEDI_SCHEDULER_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_REMEDI_SCHEDULER_GROUP_SIZE:-8}"
LR="${DRM_REMEDI_SCHEDULER_LR:-3e-5}"
BOUNDARY_REWARD_COEF="${DRM_REMEDI_BOUNDARY_REWARD_COEF:-0.5}"
SEED="${DRM_REMEDI_SCHEDULER_SEED:-820091}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(100 250 500)

test "$STEPS" -eq 500 || {
  echo "prespecified RemeDi residual-scheduler pilot requires 500 steps" >&2
  exit 1
}
test "$BOUNDARY_REWARD_COEF" = 0.5 || {
  echo "prespecified RemeDi residual scheduler requires boundary coefficient 0.5" >&2
  exit 1
}
mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$REMEDI_RUN/REMEDI_CONFIDENCE_COMPLETE"; do
  echo "[$(date -Is)] waiting for conditional RemeDi confidence predecessor"
  sleep 60
done
if ! test -f "$REMEDI_RUN/REMEDI_RL_PRECURSOR_PASSED"; then
  echo "[$(date -Is)] RemeDi precursor did not pass; scheduler RL skipped"
  touch "$RUN_ROOT/REMEDI_SCHEDULER_RL_SKIPPED" \
    "$RUN_ROOT/REMEDI_SCHEDULER_RL_COMPLETE"
  exit 0
fi

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$REMEDI_RUN/train/summary.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
QUALITY_CHECKPOINT="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["checkpoint"])' "$REMEDI_RUN/train/summary.json")"
test -s "$QUALITY_CHECKPOINT"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_revocable_scheduler_training.py \
    tests/test_drm_rl.py tests/test_route_loop.py \
    -k 'scheduler or remedi_prior'
  "$PY" -m py_compile train_revocable_scheduler.py evaluate_checkpoint.py \
    models/drm_rl.py models/recursive_reasoning/rm.py
  bash -n scripts/run_gh200_w2048_remedi_scheduler_rl.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
QUALITY_SHA="$(sha256sum "$QUALITY_CHECKPOINT" | awk '{print $1}')"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2509.23653
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
quality_checkpoint=$QUALITY_CHECKPOINT
quality_checkpoint_sha256=$QUALITY_SHA
quality_head_update_during_rl=none
solver_update=none; exact source DRM frozen
training_split=support-derived train only; dynamic online complete augmentations
query_labels_loaded_for_training=false
initial_policy=stopped dense RemeDi correctness log-odds
trained_policy=zero-initialized residual Plackett-Luce scheduler
reward=terminal ARC verifier plus $BOUNDARY_REWARD_COEF x retained-cell boundary correctness
scheduler_steps=$STEPS
scheduler_prompt_batch=$PROMPT_BATCH
scheduler_group_size=$GROUP_SIZE
scheduler_learning_rate=$LR cosine; warmup 100; minimum ratio 0.1
scheduler_optimizer=AdamW beta2 0.99 weight_decay 0.1 max_grad_norm 0.2
scheduler_policy_epochs=2
scheduler_ppo_clip=0.5
milestones=100 250 500
primary_selection=AIRV32 NFE16 pass@2 then pass@1 pass@5 pass@10 cell
controls=random confidence RemeDi-prior-only uniform-init scheduler when available
eval_seed=$EVAL_SEED
EOF

checkpoint_valid() {
  local path="$1" step="$2" expected_group="${3:-8}"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_SHA" "$QUALITY_SHA" "$step" \
    "$expected_group" "$BOUNDARY_REWARD_COEF" <<'PY_CHECKPOINT'
import math,sys,torch
x=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert x['schema_version']==1
assert x['policy_semantics']=='revocable_eligible_ordered_prefix_with_remedi_prior_v1'
assert x['source_checkpoint_sha256']==sys.argv[2]
assert x['quality_head_checkpoint_sha256']==sys.argv[3]
assert int(x['training_step'])==int(sys.argv[4])
assert x['feature_schema'][-1]=='remedi_confidence_probability'
assert x['scheduler_config']['input_dim']==7
assert x['scheduler_config']['prior_feature_index']==6
assert math.isclose(float(x['scheduler_config']['prior_logit_scale']),1.0)
cfg=x['training_config']
assert cfg['group_size']==int(sys.argv[5])
assert cfg['algorithm']=='frozen_drm_remedi_prior_residual_scheduler_grpo'
assert cfg['quality_head_updates']==0
assert cfg['advantage_normalization']=='center'
assert math.isclose(float(cfg['boundary_reward_coef']),float(sys.argv[6]))
PY_CHECKPOINT
}

if ! test -s "$RUN_ROOT/prior/revocable_scheduler_step_0.pt"; then
  mkdir -p "$RUN_ROOT/prior"
  "$PY" - "$SOURCE_CHECKPOINT" "$SOURCE_SHA" "$QUALITY_SHA" \
    "$RUN_ROOT/prior" <<'PY_PRIOR'
import sys,torch
from models.drm_rl import RevocableSchedulerHead
from train_revocable_scheduler import (
    REMEDI_FEATURE_SCHEMA, REMEDI_POLICY_SEMANTICS, save_scheduler_checkpoint,
)
head=RevocableSchedulerHead(input_dim=7,hidden_dim=128,num_heads=2,num_layers=1,
    feedforward_dim=512,prior_feature_index=6,prior_logit_scale=1.0)
optimizer=torch.optim.AdamW(head.parameters(),lr=3e-5,betas=(0.9,0.99),weight_decay=0.1)
config={'input_dim':7,'hidden_dim':128,'num_heads':2,'num_layers':1,
        'feedforward_dim':512,'prior_feature_index':6,'prior_logit_scale':1.0}
training={'algorithm':'frozen_drm_remedi_prior_residual_scheduler_grpo',
          'group_size':8,'advantage_normalization':'center',
          'boundary_reward_coef':0.5,'quality_head_updates':0,
          'artifact_role':'zero-update RemeDi prior control'}
save_scheduler_checkpoint(head,optimizer,output_dir=sys.argv[4],step=0,keep=1,
    source_checkpoint=sys.argv[1],source_checkpoint_sha256=sys.argv[2],
    scheduler_config=config,training_config=training,
    feature_schema=REMEDI_FEATURE_SCHEMA,policy_semantics=REMEDI_POLICY_SEMANTICS,
    quality_head_checkpoint_sha256=sys.argv[3])
PY_PRIOR
fi
checkpoint_valid "$RUN_ROOT/prior/revocable_scheduler_step_0.pt" 0 8

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  rm -rf "$RUN_ROOT/smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --quality-head-checkpoint "$QUALITY_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_ROOT/smoke" --run-name drm_w2048_remedi_scheduler_smoke \
      --steps 1 --prompt-batch-size 2 --group-size 2 --hidden-size 128 \
      --num-heads 2 --num-layers 1 --feedforward-size 512 \
      --learning-rate "$LR" --warmup-steps 1 --policy-epochs 2 --ppo-clip 0.5 \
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
    echo "incomplete RemeDi scheduler arm exists; refusing overwrite" >&2
    exit 1
  }
  mkdir -p "$RUN_ROOT/arm"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --quality-head-checkpoint "$QUALITY_CHECKPOINT" --data-path "$TRAIN_DATA" \
      --output-dir "$RUN_ROOT/arm" --run-name drm_w2048_remedi_scheduler_500 \
      --steps "$STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 100 --min-lr-ratio 0.1 --policy-epochs 2 --ppo-clip 0.5 \
      --entropy-coef 0 --advantage-normalization center --adam-beta2 0.99 \
      --weight-decay 0.1 --boundary-reward-coef "$BOUNDARY_REWARD_COEF" \
      --checkpoint-interval 50 --checkpoint-keep 12 --max-grad-norm 0.2 \
      --seed "$SEED" --disable-compile --wandb-mode online
fi
for step in "${MILESTONES[@]}"; do
  checkpoint_valid "$RUN_ROOT/arm/revocable_scheduler_step_$step.pt" "$step"
done

metrics_valid() {
  local path="$1" mode="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_CHECKPOINT" "$mode" "$views" \
    "$QUALITY_SHA" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
mode=sys.argv[3]; views=int(sys.argv[4]); quality_sha=sys.argv[5]
group='ARC/arc2_holdout30'; m=x['metrics']
for k in (1,2,5,10,views): assert math.isfinite(float(m[f'{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
s=x['benchmark']['revocable_scheduler']; q=x['benchmark']['prism_quality_head']
uses_quality=mode in {'prior','residual'}
assert bool(s['enabled'])==(mode in {'prior','residual','uniform'})
assert bool(q['enabled'])==uses_quality
if uses_quality:
    assert q['checkpoint_sha256']==quality_sha
    assert q['used_by_revocable_scheduler'] is True
PY_METRICS
}

evaluate_one() {
  local mode="$1" tag="$2" views="$3" scheduler_path="${4:-}"
  local out="$RUN_ROOT/evals/$tag/airv$views/step_5000"
  local metrics="$out/metrics.json"
  if metrics_valid "$metrics" "$mode" "$views"; then return; fi
  mkdir -p "$(dirname "$out")"
  local scheduler_args=() quality_args=()
  if test "$mode" = prior || test "$mode" = residual || test "$mode" = uniform; then
    scheduler_args=(--revocable-scheduler-checkpoint "$scheduler_path")
  fi
  if test "$mode" = prior || test "$mode" = residual; then
    quality_args=(--prism-quality-head-checkpoint "$QUALITY_CHECKPOINT")
  fi
  local confidence=false
  test "$mode" = confidence && confidence=true
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$(dirname "$out")" \
      --step 5000 "${scheduler_args[@]}" "${quality_args[@]}" \
      global_batch_size="$EVAL_BATCH" \
      "data_paths=[$SUITES/aug$views]" "data_paths_test=[$SUITES/aug$views]" \
      eval_seed="$EVAL_SEED" arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$mode" "$views"
}

evaluate_one random random 32
evaluate_one confidence confidence 32
evaluate_one prior remedi_prior_only 32 \
  "$RUN_ROOT/prior/revocable_scheduler_step_0.pt"
for step in "${MILESTONES[@]}"; do
  evaluate_one residual "remedi_residual_step$step" 32 \
    "$RUN_ROOT/arm/revocable_scheduler_step_$step.pt"
done

# Include the existing uniform-initialized scheduler when that earlier arm is
# available.  It is informative but never blocks this conditional experiment.
if test -f "$UNIFORM_RUN/REVOCABLE_SCHEDULER_RL_COMPLETE" \
  && test -s "$UNIFORM_RUN/winner.json"; then
  UNIFORM_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["scheduler_step"])' "$UNIFORM_RUN/winner.json")"
  UNIFORM_CHECKPOINT="$UNIFORM_RUN/arm/revocable_scheduler_step_$UNIFORM_STEP.pt"
  evaluate_one uniform uniform_scheduler 32 "$UNIFORM_CHECKPOINT"
fi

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
rows=[row('random','control'),row('confidence','control'),
      row('remedi_prior_only','prior',0)]
uniform=root/'evals/uniform_scheduler/airv32/step_5000/metrics.json'
if uniform.is_file(): rows.append(row('uniform_scheduler','control'))
residual=[row(f'remedi_residual_step{s}','residual',s) for s in steps]
rows.extend(residual)
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],
              r['cell_accuracy'],-int(r['scheduler_step'] or 0))
winner=max(residual,key=key); baseline=max((r for r in rows if r['kind']!='residual'),key=key)
payload={'selection':'pass@2,p1,p5,p10,cell; earliest residual step breaks ties',
         'rows':rows,'best_residual':winner,'best_non_residual':baseline,
         'promote':key(winner)>key(baseline),
         'causal_question':'Does residual RL improve a fixed RemeDi confidence prior?'}
(root/'winner.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SELECT

PROMOTE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promote"]))' "$RUN_ROOT/winner.json")"
if test "$PROMOTE" -eq 1; then
  WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_residual"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
  BASELINE_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_non_residual"]["arm"])' "$RUN_ROOT/winner.json")"
  evaluate_one residual remedi_residual_winner 128 \
    "$RUN_ROOT/arm/revocable_scheduler_step_$WINNER_STEP.pt"
  case "$BASELINE_ARM" in
    remedi_prior_only)
      evaluate_one prior baseline_winner 128 \
        "$RUN_ROOT/prior/revocable_scheduler_step_0.pt" ;;
    uniform_scheduler)
      evaluate_one uniform baseline_winner 128 "$UNIFORM_CHECKPOINT" ;;
    random|confidence)
      evaluate_one "$BASELINE_ARM" baseline_winner 128 ;;
    *) echo "unknown baseline arm $BASELINE_ARM" >&2; exit 1 ;;
  esac
fi

"$PY" - "$RUN_ROOT" "$PROMOTE" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); promote=bool(int(sys.argv[2]))
selection=json.loads((root/'winner.json').read_text())
summary={'paper':'RemeDi','protocol':'frozen DRM and confidence head; residual scheduler GRPO only',
         'source_checkpoint_update':False,'quality_head_update':False,
         'query_labels_used_for_training':False,'airv32_selection':selection,
         'airv128_confirmation_triggered':promote}
if promote:
    summary['airv128_metrics']={
        tag:json.loads((root/f'evals/{tag}/airv128/step_5000/metrics.json').read_text())
        for tag in ('remedi_residual_winner','baseline_winner')}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/REMEDI_SCHEDULER_RL_COMPLETE"
echo "[$(date -Is)] RemeDi confidence-prior residual scheduler complete"
