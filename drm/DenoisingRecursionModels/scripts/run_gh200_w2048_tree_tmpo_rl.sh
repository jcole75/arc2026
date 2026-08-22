#!/usr/bin/env bash
set -euo pipefail

# Shared-prefix tree-RL pilot. It is deliberately last in the queue: existing
# flat-rollout and row-aligned studies finish before this session consumes GPU.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_tree_tmpo_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
ROW_RUN="${DRM_ROW_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_tree_tmpo_rl_20260809}"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-100}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-8}"
GROUP_SIZE=4
BRANCHING_FACTOR=2
BRANCH_INDICES=(12 15)
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-820083}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
CHECKPOINT_INTERVAL=25
MILESTONES=(25 50 75 100)

if [[ "$RL_STEPS" != 100 ]]; then
  echo "This prespecified pilot requires DRM_RL_STEPS=100; got $RL_STEPS" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$ROW_RUN/ROW_ALIGNED_GRPO_COMPLETE"; do
  echo "[$(date -Is)] waiting for row-aligned GRPO pilot"
  sleep 60
done

if ! test -f "$RUN_ROOT/TREE_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'tree or tmpo or latent_action or plackett'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_tree_tmpo_rl.sh
  touch "$RUN_ROOT/TREE_PREFLIGHT_COMPLETE"
fi

cp "$ROW_RUN/source_selection.json" "$RUN_ROOT/source_selection.json"
eval "$("$PY" - "$RUN_ROOT/source_selection.json" <<'PY_SOURCE'
import json,shlex,sys
from pathlib import Path
selection=json.load(open(sys.argv[1]))
assert selection['selection_uses_query_labels'] is True
assert selection['deployable_selection'] is False
winner=selection['winner']; checkpoint=winner['checkpoint']
print('SOURCE_CHECKPOINT='+shlex.quote(checkpoint))
print('SOURCE_CONFIG='+shlex.quote(str(Path(checkpoint).parent/'all_config.yaml')))
print('SOURCE_STEP='+shlex.quote(str(winner['step'])))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
protocol=coverage-first shared-prefix binary depth-two terminal-return control versus bottom-up versus Softmax-TB
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_ttt_step=$SOURCE_STEP
source_selection_uses_query_labels=true
source_selection_deployable=false
training_data=$TRAIN_DATA
tree_branch_indices=${BRANCH_INDICES[*]}
tree_branching_factor=$BRANCHING_FACTOR
tree_leaves=$GROUP_SIZE
tmpo_beta=1.0
tmpo_path_log_prob_scale=1/900
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_seed=$RL_SEED
selection=AIRV32 pass@max then pass@2 pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

validate_checkpoint() {
  local arm="$1" step="$2" total="$3"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$arm" "$step" "$total" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,arm,step,total=sys.argv[1:]
m=json.load(open(metadata_path)); assert m['load_checkpoint']==source
expected=arm if arm in {'terminal','bottom_up'} else 'tmpo'
assert m['tree_objective']==expected
assert m['tree_branch_indices']==[12,15]
assert int(m['tree_branching_factor'])==2 and int(m['group_size'])==4
assert int(m['policy_epochs'])==1 and int(m['augmentation_views'])==1
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==int(step) and int(payload['total_steps'])==int(total)
PY_VALIDATE
}

run_tree() {
  local arm="$1" objective="$2" steps="$3" prompt_batch="$4" interval="$5"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$steps" "$steps" 2>/dev/null; then return; fi
  test ! -e "$out/rl_run.json" || { echo "refusing incomplete arm=$arm" >&2; exit 1; }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$steps" --prompt-batch-size "$prompt_batch" --group-size 4 \
      --augmentation-views 1 --token-objective reinforce \
      --tree-objective "$objective" --tree-branch-indices 12 15 \
      --tree-branching-factor 2 --tmpo-beta 1.0 \
      --tree-path-log-prob-scale 0.0011111111111111111 \
      --policy-epochs 1 --optimizer adam_atan2 --learning-rate "$RL_LR" \
      --sft-coef 0.25 --entropy-coef 0 --token-temperature 0.9 \
      --position-temperature 0.5 --checkpoint-interval "$interval" \
      --checkpoint-keep 8 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --disable-compile --wandb-project ARC-2026-DRM-RL
  validate_checkpoint "$arm" "$steps" "$steps"
}

# Fail fast on the real width-2048 checkpoint before the bounded study.
if ! test -f "$RUN_ROOT/TREE_CUDA_SMOKE_COMPLETE"; then
  run_tree smoke tmpo 1 1 1
  touch "$RUN_ROOT/TREE_CUDA_SMOKE_COMPLETE"
fi

run_tree terminal terminal "$RL_STEPS" "$PROMPT_BATCH" "$CHECKPOINT_INTERVAL"
run_tree bottom_up bottom_up "$RL_STEPS" "$PROMPT_BATCH" "$CHECKPOINT_INTERVAL"
run_tree tmpo tmpo "$RL_STEPS" "$PROMPT_BATCH" "$CHECKPOINT_INTERVAL"
for arm in terminal bottom_up tmpo; do
  for step in "${MILESTONES[@]}"; do validate_checkpoint "$arm" "$step" "$RL_STEPS"; done
done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_METRICS'
import json,math,sys
x=json.load(open(sys.argv[1])); assert x['checkpoint']==sys.argv[2]
assert int(x['step'])==int(sys.argv[3]); views=int(sys.argv[4]); group='ARC/arc2_holdout30'
for k in (1,2,5,10,views): assert math.isfinite(float(x['metrics'][f'{group}/pass@{k}']))
assert math.isfinite(float(x['metrics']['all']['accuracy']))
PY_METRICS
}

evaluate_one() {
  local label="$1" checkpoint="$2" step="$3" views="$4"
  local out="$RUN_ROOT/evals/random_${label}/airv${views}"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

evaluate_one control "$SOURCE_CHECKPOINT" "$SOURCE_STEP" 32
for arm in terminal bottom_up tmpo; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" "$RUN_ROOT/arms/$arm/step_$step" "$step" 32
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]; group='ARC/arc2_holdout30'
for arm in ('control','terminal','bottom_up','tmpo'):
  for path in sorted((root/f'evals/random_{arm}/airv32').glob('step_*/metrics.json')):
    x=json.loads(path.read_text()); m=x['metrics']; step=int(path.parent.name[5:])
    rows.append({'arm':arm,'rl_step':0 if arm=='control' else step,'checkpoint':x['checkpoint'],
      **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
      'cell_accuracy':float(m['all']['accuracy']),'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (32,2,1,5,10))+(r['cell_accuracy'],)
winners={arm:max((r for r in rows if r['arm']==arm),key=key) for arm in ('terminal','bottom_up','tmpo')}
summary={'selection':'pass@max,p2,p1,p5,p10,cell','rows':rows,'arm_winners':winners,
         'winner':max(winners.values(),key=key)}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(summary['winner'],indent=2)+'\n')
PY_SUMMARY

evaluate_one control "$SOURCE_CHECKPOINT" "$SOURCE_STEP" 128
for arm in terminal bottom_up tmpo; do
  eval "$("$PY" - "$RUN_ROOT/airv32_summary.json" "$arm" <<'PY_WINNER'
import json,shlex,sys
r=json.load(open(sys.argv[1]))['arm_winners'][sys.argv[2]]
print('ARM_STEP='+shlex.quote(str(r['rl_step'])))
print('ARM_CHECKPOINT='+shlex.quote(r['checkpoint']))
PY_WINNER
)"
  evaluate_one "$arm" "$ARM_CHECKPOINT" "$ARM_STEP" 128
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$RUN_ROOT/evals/random_control/airv128/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/random_$arm/airv128/step_$ARM_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/control_vs_${arm}_airv128.json"
done

touch "$RUN_ROOT/TREE_TMPO_RL_COMPLETE"
echo "[$(date -Is)] shared-prefix tree RL pilot complete"
