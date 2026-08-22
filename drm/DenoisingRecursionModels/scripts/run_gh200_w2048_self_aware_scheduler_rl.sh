#!/usr/bin/env bash
set -euo pipefail

# Frozen-solver generation-order experiment inspired by Self-Aware Scheduling
# (arXiv:2606.23567).  It compares ordinary terminal-reward scheduler GRPO with
# a dense frozen-denoiser path-likelihood objective from the identical source,
# initialization, rollout seed, optimizer, and compute budget.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_self_aware_scheduler_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
SOURCE_DIR="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux"
SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_6250"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
SUITE32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
SUITE128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
BASELINE_METRICS="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/metrics.json"
PSN_RUN="$BASE/runs/drm_w2048_conjoint50k_psn_grpo_20260811"
WAIT_MARKER="${DRM_WAIT_MARKER:-$PSN_RUN/PSN_FORMAL_TERMINAL}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_self_aware_scheduler_rl_20260810}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
STEPS="${DRM_SELF_AWARE_STEPS:-250}"
PROMPT_BATCH="${DRM_SELF_AWARE_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_SELF_AWARE_GROUP_SIZE:-8}"
LR="${DRM_SELF_AWARE_LR:-3e-5}"
SEED="${DRM_SELF_AWARE_SEED:-820101}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(50 125 250)
ARMS=(terminal_exact self_aware_path)

test "$STEPS" -eq 250
mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for parameter-noise frontier marker: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] parameter-noise frontier complete; waiting for its CUDA context to exit"
  sleep 10
done
for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITE32/eval_suite_manifest.json" \
  "$SUITE128/eval_suite_manifest.json" "$BASELINE_METRICS"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_revocable_scheduler_training.py tests/test_drm_rl.py
  "$PY" -m pytest -q tests/test_audit_ttt_eval_lineage.py
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py \
    train_revocable_scheduler.py evaluate_checkpoint.py \
    scripts/audit_ttt_eval_lineage.py
  bash -n scripts/run_gh200_w2048_self_aware_scheduler_rl.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$SOURCE_DIR/finetune_report.json" \
    --eval-data-root "$SUITE32" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2606.23567
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1650000
source_ttt_step=6250
source_ttt_examples=100000
source_ttt_endpoint=clean input; input corruption and auxiliary weight exactly zero
solver_update=none; exact source DRM frozen
training_split=official support pairs only; dynamic online complete augmentations
query_labels_loaded_for_training=false
action=revocable fixed-quota Plackett-Luce retained-cell prefix
paper_deviation=block revocable DRM trajectory rather than monotone one-cell reveals
terminal_exact_reward=group-relative terminal ARC verifier only
self_aware_path_reward=sum of per-boundary mean frozen-solver support-target log probabilities
self_aware_credit=trajectory return group-normalized then replayed at every boundary
scheduler_steps=$STEPS
prompt_batch=$PROMPT_BATCH
group_size=$GROUP_SIZE
optimizer=AdamW lr $LR beta2 0.99 weight_decay 0.1 max_grad_norm 0.2
policy_epochs=2
ppo_clip=0.5
seed=$SEED
milestones=${MILESTONES[*]}
evaluation=full ARC-1.5 hard100 plus ARC-2 full120 at AIRV32; AIRV128 only for strict self-aware win
selection=combined pass@2 then ARC2 pass@2 then combined pass@32 then ARC2 pass@32 then cell accuracy
EOF

checkpoint_valid() {
  local path="$1" step="$2" terminal_coef="$3" self_aware_coef="$4" expected_group="${5:-8}"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_SHA" "$step" "$expected_group" \
    "$terminal_coef" "$self_aware_coef" <<'PY_CHECKPOINT'
import math,sys,torch
x=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
assert x['schema_version']==1
assert x['policy_semantics']=='revocable_eligible_ordered_prefix_v1'
assert x['source_checkpoint_sha256']==sys.argv[2]
assert int(x['training_step'])==int(sys.argv[3])
cfg=x['scheduler_config']; train=x['training_config']
assert cfg['input_dim']==6
assert train['algorithm']=='frozen_drm_revocable_scheduler_grpo'
assert train['exact_reward_mode']=='decoded'
assert train['exact_reward_semantics']==(
 'evaluator_maximum_color_rectangle_at_augmented_output_origin')
assert train['group_size']==int(sys.argv[4])
assert train['advantage_normalization']=='center'
assert math.isclose(float(train['terminal_reward_coef']),float(sys.argv[5]))
assert math.isclose(float(train['self_aware_reward_coef']),float(sys.argv[6]))
assert math.isclose(float(train['boundary_reward_coef']),0.0)
expected='sum_of_boundary_mean_frozen_target_log_prob_replayed_over_trajectory' if float(sys.argv[6]) else 'disabled'
assert train['self_aware_reward_semantics']==expected
PY_CHECKPOINT
}

train_arm() {
  local arm="$1" terminal_coef="$2" self_aware_coef="$3" save_initial="$4"
  local out="$RUN_ROOT/$arm"
  if checkpoint_valid "$out/revocable_scheduler_step_250.pt" 250 \
      "$terminal_coef" "$self_aware_coef"; then return; fi
  test ! -e "$out/scheduler_run.json" || {
    echo "incomplete $arm exists; refusing overwrite" >&2
    exit 1
  }
  local initial_arg=()
  test "$save_initial" = true && initial_arg=(--save-initial-checkpoint)
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "drm_w2048_conjoint50k_${arm}_scheduler_250" \
      --steps "$STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 50 --min-lr-ratio 0.1 --policy-epochs 2 --ppo-clip 0.5 \
      --entropy-coef 0 --advantage-normalization center --adam-beta2 0.99 \
      --weight-decay 0.1 --boundary-reward-coef 0 \
      --terminal-reward-coef "$terminal_coef" \
      --self-aware-reward-coef "$self_aware_coef" \
      --checkpoint-interval 25 --checkpoint-keep 14 --max-grad-norm 0.2 \
      --seed "$SEED" --disable-compile --wandb-mode online "${initial_arg[@]}"
  for step in "${MILESTONES[@]}"; do
    checkpoint_valid "$out/revocable_scheduler_step_$step.pt" "$step" \
      "$terminal_coef" "$self_aware_coef"
  done
}

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  rm -rf "$RUN_ROOT/smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_revocable_scheduler.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/smoke" \
      --run-name drm_w2048_self_aware_scheduler_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --hidden-size 128 --num-heads 2 \
      --num-layers 1 --feedforward-size 512 --learning-rate "$LR" \
      --warmup-steps 1 --policy-epochs 2 --ppo-clip 0.5 \
      --advantage-normalization center --adam-beta2 0.99 --weight-decay 0.1 \
      --max-grad-norm 0.2 --entropy-coef 0 --boundary-reward-coef 0 \
      --terminal-reward-coef 0 --self-aware-reward-coef 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --seed "$SEED" \
      --disable-compile --wandb-mode disabled
  checkpoint_valid "$RUN_ROOT/smoke/revocable_scheduler_step_1.pt" 1 0 1 2
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

train_arm terminal_exact 1 0 true
train_arm self_aware_path 0 1 false

metrics_valid() {
  local path="$1" views="$2"
  test -s "$path" || return 1
  "$PY" - "$path" "$SOURCE_CHECKPOINT" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
v=int(sys.argv[3]); m=x['metrics']
for group in ('ARC','ARC/arc15_hard100','ARC/arc2_full120'):
    for k in (1,2,5,10,v): assert math.isfinite(float(m[f'{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
assert x['benchmark']['revocable_scheduler']['enabled']
PY_METRICS
}

evaluate_one() {
  local tag="$1" views="$2" scheduler_path="$3"
  local suite="$SUITE32"; test "$views" -eq 128 && suite="$SUITE128"
  local out="$RUN_ROOT/evals/$tag/airv$views/step_6250"
  if metrics_valid "$out/metrics.json" "$views"; then return; fi
  mkdir -p "$(dirname "$out")"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$(dirname "$out")" \
      --step 6250 --revocable-scheduler-checkpoint "$scheduler_path" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$suite]" \
      "data_paths_test=[$suite]" eval_seed="$EVAL_SEED" \
      arch.diffusion_num_inference_steps=16 \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$out/metrics.json" "$views"
}

evaluate_one uniform_step0 32 "$RUN_ROOT/terminal_exact/revocable_scheduler_step_0.pt"
for arm in "${ARMS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "${arm}_step${step}" 32 \
      "$RUN_ROOT/$arm/revocable_scheduler_step_$step.pt"
  done
done

"$PY" - "$RUN_ROOT" "$BASELINE_METRICS" "${MILESTONES[*]}" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); baseline_path=Path(sys.argv[2]); steps=[int(x) for x in sys.argv[3].split()]
def unpack(path,arm,step=None):
    x=json.loads(Path(path).read_text()); m=x['metrics']
    return {'arm':arm,'scheduler_step':step,
      'combined_pass1':float(m['ARC/pass@1']),'combined_pass2':float(m['ARC/pass@2']),
      'combined_pass32':float(m['ARC/pass@32']),
      'arc15_pass2':float(m['ARC/arc15_hard100/pass@2']),
      'arc15_pass32':float(m['ARC/arc15_hard100/pass@32']),
      'arc2_pass2':float(m['ARC/arc2_full120/pass@2']),
      'arc2_pass32':float(m['ARC/arc2_full120/pass@32']),
      'cell_accuracy':float(m['all']['accuracy']),'metrics_path':str(path)}
rows=[unpack(baseline_path,'source_random'),
      unpack(root/'evals/uniform_step0/airv32/step_6250/metrics.json','uniform_step0',0)]
for arm in ('terminal_exact','self_aware_path'):
    rows += [unpack(root/f'evals/{arm}_step{s}/airv32/step_6250/metrics.json',arm,s) for s in steps]
key=lambda r:(r['combined_pass2'],r['arc2_pass2'],r['combined_pass32'],r['arc2_pass32'],r['cell_accuracy'],-int(r['scheduler_step'] or 0))
terminal=max((r for r in rows if r['arm']=='terminal_exact'),key=key)
selfaware=max((r for r in rows if r['arm']=='self_aware_path'),key=key)
control=max((r for r in rows if r['arm'] in {'source_random','uniform_step0'}),key=key)
promote=key(selfaware)>key(terminal) and key(selfaware)>key(control)
payload={'selection':'combined p2, ARC2 p2, combined p32, ARC2 p32, cell; earliest step breaks ties',
         'rows':rows,'best_terminal':terminal,'best_self_aware':selfaware,
         'best_control':control,'promote_self_aware_to_airv128':promote}
(root/'winner.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SELECT

PROMOTE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["promote_self_aware_to_airv128"]))' "$RUN_ROOT/winner.json")"
if test "$PROMOTE" -eq 1; then
  SELF_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_self_aware"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
  TERM_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_terminal"]["scheduler_step"])' "$RUN_ROOT/winner.json")"
  evaluate_one self_aware_winner 128 "$RUN_ROOT/self_aware_path/revocable_scheduler_step_$SELF_STEP.pt"
  evaluate_one terminal_winner 128 "$RUN_ROOT/terminal_exact/revocable_scheduler_step_$TERM_STEP.pt"
fi

"$PY" - "$RUN_ROOT" "$PROMOTE" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); promote=bool(int(sys.argv[2]))
x={'paper':'Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models',
   'protocol':'frozen DRM self-aware revocable scheduler; matched terminal-reward control',
   'source_checkpoint_update':False,'query_labels_used_for_training':False,
   'airv32_selection':json.loads((root/'winner.json').read_text()),
   'airv128_confirmation_triggered':promote}
if promote:
    x['airv128_metrics']={tag:json.loads((root/f'evals/{tag}/airv128/step_6250/metrics.json').read_text()) for tag in ('self_aware_winner','terminal_winner')}
(root/'summary.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
print(json.dumps(x,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/SELF_AWARE_SCHEDULER_RL_COMPLETE"
echo "[$(date -Is)] self-aware scheduler RL complete"
