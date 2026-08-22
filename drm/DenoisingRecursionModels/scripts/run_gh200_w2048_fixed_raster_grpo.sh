#!/usr/bin/env bash
set -euo pipefail

# JustGRPO-inspired ARC adaptation. Literal token-by-token AR decoding would
# cost up to 900 DRM calls, so this screen instead fixes the existing 16-step
# commit schedule to deterministic row-major prefixes during RL exploration.
# Native random/confidence parallel inference is unchanged.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_fixed_raster_grpo_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_ta_grpo_20260810}"
ROW_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_fixed_raster_grpo_20260810}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-100}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-4}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-260115165}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(50 100)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/diagnostics" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/TA_GRPO_COMPLETE"; do
  echo "[$(date -Is)] waiting for transform-augmented GRPO predecessor"
  sleep 60
done

if ! test -f "$RUN_ROOT/FIXED_RASTER_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'raster or transform_augmented'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_fixed_raster_grpo.sh
  touch "$RUN_ROOT/FIXED_RASTER_PREFLIGHT_COMPLETE"
fi

eval "$("$PY" - "$ROW_RUN/source_selection.json" <<'PY_SOURCE'
import json,shlex,sys
s=json.load(open(sys.argv[1])); w=s['winner']
assert s['selection_uses_query_labels'] is True and s['deployable_selection'] is False
print('SOURCE_CHECKPOINT='+shlex.quote(w['checkpoint']))
print('SOURCE_STEP='+shlex.quote(str(w['step'])))
print('SOURCE_CONFIG='+shlex.quote(str(__import__('pathlib').Path(w['checkpoint']).parent/'all_config.yaml')))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"; test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
paper=https://arxiv.org/abs/2601.15165
protocol=sampled joint position policy vs sampled token-only vs fixed block-raster token-only exploration
adaptation=16-step scheduled raster prefixes, not literal 900-step token autoregression
inference=native random and confidence parallel DRM; no raster constraint
source_checkpoint=$SOURCE_CHECKPOINT
source_ttt_step=$SOURCE_STEP
source_selection_uses_query_labels=true
source_selection_deployable=false
training_split=support-derived train only
query_split=held-out evaluation only
transforms=color permutation plus identity/left-right reflection; no translation
view_credit=faithful transform-pooled group-standard-deviation GRPO
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_rollout_rows_per_update=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
selection=AIRV32 pass@2 then pass@32 pass@1 pass@5 pass@10 cell
EOF

validate_checkpoint() {
  local arm="$1" step="$2" order="$3" position_coef="$4"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" "$order" "$position_coef" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,order,position_coef=sys.argv[1:]
m=json.load(open(metadata_path)); p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert m['load_checkpoint']==source
assert m['augmentation_view_mode']=='row_aligned'
assert m['view_credit_mode']=='transform_pooled'
assert m['view_pool_normalization']=='group_std'
assert m['rollout_position_order']==order
assert float(m['position_coef'])==float(position_coef)
assert int(p['step'])==int(step) and int(p['total_steps'])==int(total)
PY_VALIDATE
}

train_arm() {
  local arm="$1" order="$2" position_coef="$3"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$RL_STEPS" "$order" "$position_coef" 2>/dev/null; then
    echo "[$(date -Is)] reusing arm=$arm"; return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete fixed-raster arm exists; refusing overwrite: $out" >&2; exit 1
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode row_aligned --view-credit-mode transform_pooled \
      --view-pool-normalization group_std --generalization-advantage-coef 0 \
      --local-advantage-coef 1 --rollout-position-order "$order" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef "$position_coef" --entropy-coef 1e-3 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 50 --checkpoint-keep 2 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$step" "$order" "$position_coef"
  done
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
  local out="$RUN_ROOT/evals/$arm/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"; local confidence=false
  test "$remasking" = confidence && confidence=true
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

evaluate_one control random 32 "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
train_arm sampled_joint sampled 1.0
train_arm sampled_token_only sampled 0.0
train_arm raster_token_only raster 0.0
for arm in sampled_joint sampled_token_only raster_token_only; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" random 32 "$RUN_ROOT/arms/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]; group='ARC/arc2_holdout30'
for arm in ('control','sampled_joint','sampled_token_only','raster_token_only'):
    for path in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(path.read_text()); m=x['metrics']; step=int(path.parent.name[5:])
        rows.append({'arm':arm,'rl_step':0 if arm=='control' else step,
          'checkpoint':x['checkpoint'],
          **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
          'cell_accuracy':float(m['all']['accuracy']),
          'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (2,32,1,5,10))+(r['cell_accuracy'],)
winners={arm:max((r for r in rows if r['arm']==arm),key=key)
  for arm in ('sampled_joint','sampled_token_only','raster_token_only')}
summary={'selection':'pass@2, pass@32, pass@1, pass@5, pass@10, cell',
 'rows':rows,'arm_winners':winners,'winner':max(winners.values(),key=key),
 'causal_contrasts':{
   'position_loss':'sampled_joint vs sampled_token_only',
   'exploration_order':'sampled_token_only vs raster_token_only'}}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(summary['winner'],indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

for arm in sampled_joint sampled_token_only raster_token_only; do
  eval "$("$PY" - "$RUN_ROOT/airv32_summary.json" "$arm" <<'PY_WIN'
import json,shlex,sys
w=json.load(open(sys.argv[1]))['arm_winners'][sys.argv[2]]
print('ARM_STEP='+shlex.quote(str(w['rl_step']))); print('ARM_CHECKPOINT='+shlex.quote(w['checkpoint']))
PY_WIN
)"
  for remasking in random confidence; do
    evaluate_one control "$remasking" 128 "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
    evaluate_one "$arm" "$remasking" 128 "$ARM_CHECKPOINT" "$ARM_STEP"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$RUN_ROOT/evals/control/$remasking/airv128/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$RUN_ROOT/evals/$arm/$remasking/airv128/step_$ARM_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --output "$RUN_ROOT/diagnostics/control_vs_${arm}_${remasking}_airv128.json"
  done
done

touch "$RUN_ROOT/FIXED_RASTER_GRPO_COMPLETE"
echo "[$(date -Is)] fixed-raster GRPO screen complete"
