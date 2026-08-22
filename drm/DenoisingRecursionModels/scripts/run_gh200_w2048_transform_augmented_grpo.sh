#!/usr/bin/env bash
set -euo pipefail

# TA-GRPO-inspired symmetry-pooled/Dr. GRPO screen for the user's
# color-plus-horizontal ARC transform grouping. It implements the paper's
# joint advantage group, but not original-prompt likelihood anchoring.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_ta_grpo_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE_RUN="${DRM_SOURCE_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809}"
SERIAL_PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_pkpo_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_ta_grpo_20260810}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-100}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-4}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-4}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-260122478}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(50 100)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/diagnostics" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$SERIAL_PREDECESSOR/PKPO_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for serialized PKPO predecessor"
  sleep 60
done
test -f "$SOURCE_RUN/ROW_ALIGNED_GRPO_COMPLETE"

if ! test -f "$RUN_ROOT/TA_GRPO_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_train_drm_rl_views.py \
    -k 'transform_augmented or row_aligned'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_transform_augmented_grpo.sh
  touch "$RUN_ROOT/TA_GRPO_PREFLIGHT_COMPLETE"
fi

eval "$("$PY" - "$SOURCE_RUN/source_selection.json" <<'PY_SOURCE'
import json, shlex, sys
selection=json.load(open(sys.argv[1])); winner=selection['winner']
assert selection['selection_uses_query_labels'] is True
assert selection['deployable_selection'] is False
print('SOURCE_CHECKPOINT='+shlex.quote(winner['checkpoint']))
print('SOURCE_STEP='+shlex.quote(str(winner['step'])))
print('SOURCE_CONFIG='+shlex.quote(str(__import__('pathlib').Path(winner['checkpoint']).parent/'all_config.yaml')))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as f:
    for chunk in iter(lambda:f.read(16<<20),b''): h.update(chunk)
print(h.hexdigest())
PY_SHA
)"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
protocol=matched row-aligned local GRPO vs TA-GRPO-inspired symmetry-pooled GRPO vs pooled center-only Dr. GRPO
paper=https://arxiv.org/abs/2601.22478
paper_equation_3_joint_advantages=true
paper_equation_4_original_prompt_ratio_anchoring=false
anchoring_reason=ARC symmetry responses change color and coordinate action space; exact anchoring requires inverse canonicalization plus full recurrent replay
difficulty_scaling_analysis=https://arxiv.org/abs/2607.00152
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_ttt_step=$SOURCE_STEP
source_selection=$SOURCE_RUN/source_selection.json
serialized_predecessor=$SERIAL_PREDECESSOR/PKPO_RL_COMPLETE
source_selection_uses_query_labels=true
source_selection_deployable=false
training_split=support-derived train only
query_split=held-out evaluation only
transforms=color permutation plus identity/left-right reflection; no translation
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_rollout_rows_per_update=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
selection=AIRV32 pass@2 then pass@32 pass@1 pass@5 pass@10 cell
EOF

validate_checkpoint() {
  local arm="$1" step="$2" credit="$3" normalization="$4" row_coef="$5"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" "$credit" "$normalization" \
    "$row_coef" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,credit,norm,row_coef=sys.argv[1:]
m=json.load(open(metadata_path)); p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert m['load_checkpoint']==source
assert m['augmentation_view_mode']=='row_aligned'
assert m['view_credit_mode']==credit
assert m['view_pool_normalization']==norm
assert m['ta_grpo_original_prompt_ratio_anchoring'] is False
assert m['ta_grpo_equation_coverage']==(
    'equation_3_joint_advantages_only' if credit=='transform_pooled' else 'not_applicable'
)
assert float(m['row_exact_coef'])==float(row_coef)
assert int(p['step'])==int(step) and int(p['total_steps'])==int(total)
assert 'model_state_dict' in p
PY_VALIDATE
}

train_arm() {
  local arm="$1" credit="$2" normalization="$3" row_coef="$4"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$RL_STEPS" "$credit" "$normalization" "$row_coef" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete arm=$arm"
    return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete TA-GRPO arm exists; refusing overwrite: $out" >&2
    exit 1
  fi
  mkdir -p "$out"
  local generalized_coef=0.0
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode row_aligned --view-credit-mode "$credit" \
      --view-pool-normalization "$normalization" \
      --generalization-advantage-coef "$generalized_coef" \
      --local-advantage-coef 1.0 --row-exact-coef "$row_coef" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 50 --checkpoint-keep 2 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-project ARC-2026-DRM-RL
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$step" "$credit" "$normalization" "$row_coef"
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
  local label="$1" remasking="$2" views="$3" checkpoint="$4" step="$5"
  local out="$RUN_ROOT/evals/${label}/${remasking}/airv${views}"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  local confidence=false; test "$remasking" = confidence && confidence=true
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
train_arm local_group_std generalized group_std 0.0
train_arm ta_group_std transform_pooled group_std 0.0
train_arm ta_center_only transform_pooled center_only 0.0
train_arm ta_center_row05 transform_pooled center_only 0.5

for arm in local_group_std ta_group_std ta_center_only ta_center_row05; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" random 32 "$RUN_ROOT/arms/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]; group='ARC/arc2_holdout30'
for label in ('control','local_group_std','ta_group_std','ta_center_only','ta_center_row05'):
    for path in sorted((root/f'evals/{label}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(path.read_text()); m=x['metrics']; step=int(path.parent.name[5:])
        rows.append({'arm':label,'rl_step':0 if label=='control' else step,
          'checkpoint':x['checkpoint'],
          **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
          'cell_accuracy':float(m['all']['accuracy']),
          'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (2,32,1,5,10))+(r['cell_accuracy'],)
arm_winners={arm:max((r for r in rows if r['arm']==arm),key=key)
  for arm in ('local_group_std','ta_group_std','ta_center_only','ta_center_row05')}
winner=max(arm_winners.values(),key=key)
summary={'selection':'pass@2, pass@32, pass@1, pass@5, pass@10, cell',
  'rows':rows,'arm_winners':arm_winners,'winner':winner,
  'causal_warning':'coverage-first source selection uses held-out labels and is diagnostic only'}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

eval "$("$PY" - "$RUN_ROOT/winner.json" <<'PY_WINNER'
import json,shlex,sys
w=json.load(open(sys.argv[1])); print('WIN_ARM='+shlex.quote(w['arm']))
print('WIN_STEP='+shlex.quote(str(w['rl_step']))); print('WIN_CHECKPOINT='+shlex.quote(w['checkpoint']))
PY_WINNER
)"
for remasking in random confidence; do
  evaluate_one control "$remasking" 128 "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
  evaluate_one "$WIN_ARM" "$remasking" 128 "$WIN_CHECKPOINT" "$WIN_STEP"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$RUN_ROOT/evals/control/$remasking/airv128/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/$WIN_ARM/$remasking/airv128/step_$WIN_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/diagnostics/control_vs_${WIN_ARM}_${remasking}_airv128.json"
done

touch "$RUN_ROOT/TA_GRPO_COMPLETE"
echo "[$(date -Is)] TA-GRPO screen complete winner=$WIN_ARM step=$WIN_STEP"
