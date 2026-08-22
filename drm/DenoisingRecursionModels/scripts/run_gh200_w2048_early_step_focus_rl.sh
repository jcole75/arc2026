#!/usr/bin/env bash
set -euo pipefail

# VideoRLVR-inspired credit-location ablation. Full rollouts and terminal
# verifier rewards are identical; the two arms replay four evenly spaced
# boundaries from either the first or last half of the 16-step DRM trajectory.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_early_step_focus_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
TACO_RUN="${DRM_TACO_RUN:-$BASE/runs/drm_w2048_source_high_oracle_taco_factorial_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_early_step_focus_rl_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
SOURCE="$CONJOINT_RUN/ttt/matched_control/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/matched_control/all_config.yaml"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$TACO_RUN/TACO_FACTORIAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for serialized conditional TACO factorial"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json" \
  "$FACTORIAL_RUN/evals/matched_control/airv32/step_$RL_STEP/metrics.json"; do
  test -s "$path" || { echo "missing early-focus input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/EARLY_STEP_FOCUS_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_train_drm_rl.py \
    -k 'half_window_boundaries or half_window_boundary or rejects_unknown_boundary_selection'
  "$PY" -m py_compile train_drm_rl.py
  bash -n scripts/run_gh200_w2048_early_step_focus_rl.sh
  touch "$RUN_ROOT/EARLY_STEP_FOCUS_PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
design=compute-matched first-half versus last-half DRM replay-boundary credit
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1650000 matched ordinary continuation
source_ttt_updates=6250
source_ttt_examples=100000 dynamic online complete augmentation
training_split=758 official support pairs only
query_split=272 official query outputs used only by fixed AIRV-32 evaluation
rl_recipe=generalized GRPO AdamW step 125 matched to conjoint transfer factorial
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
gradient_boundaries=4
early_boundaries=evenly spaced over actions 0..7 of 16
late_boundaries=evenly spaced over actions 8..15 of 16
rollout_horizon=16 full steps in both arms
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=full ARC-AGI-2 pass@2 versus matched full-trajectory uniform control
paper=https://arxiv.org/abs/2605.15458
paper_mapping=credit-location test only; paper uses all first-half steps and perturbs only that window
EOF

validate_checkpoint() {
  local arm="$1" selection="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  test -s "$checkpoint" || return 1
  test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE" "$SOURCE_SHA" "$selection" <<'PY_VALIDATE'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,source_sha,selection=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['steps'])==125 and int(m['gradient_boundaries'])==4
assert m['gradient_boundary_selection']==selection
assert int(m['policy_epochs'])==1 and m['token_objective']=='reinforce'
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(8<<20),b''): h.update(block)
assert h.hexdigest()==source_sha
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==125 and int(x['total_steps'])==125
assert 'model_state_dict' in x
PY_VALIDATE
}

train_arm() {
  local arm="$1" selection="$2"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$selection" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete early-focus arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete early-focus arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1.0 --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --gradient-boundary-selection "$selection" \
      --checkpoint-interval "$RL_STEP" --checkpoint-keep 1 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online
  validate_checkpoint "$arm" "$selection"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1]); x=json.loads(p.read_text())
assert x['checkpoint']==sys.argv[2] and int(x['step'])==125
m=x['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,32):
        assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
queries=json.loads((p.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
counts=Counter(q['task_group'] for q in queries)
assert counts=={'arc15_hard100':100,'arc2_full120':172}
assert len({q['task_name'] for q in queries})==220
PY_METRICS
}

evaluate_arm() {
  local arm="$1"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  metrics_valid "$metrics" "$checkpoint"
}

train_arm early_half early_half
train_arm late_half late_half
evaluate_arm early_half
evaluate_arm late_half

"$PY" - "$RUN_ROOT" "$FACTORIAL_RUN" "$CONJOINT_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,factorial,conjoint=map(Path,sys.argv[1:])
def row(name,path):
    x=json.loads(path.read_text()); m=x['metrics']
    return {'arm':name,'checkpoint':x['checkpoint'],
        'arc15_hard100':{f'pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
        'arc2_full120':{f'pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':m['all']['accuracy'],
        'shape_accuracy':m['all'].get('shape_accuracy')}
rows=[
 row('no_rl',conjoint/'evals/post_ttt/matched_control/airv32/step_6250/metrics.json'),
 row('uniform_full',factorial/'evals/matched_control/airv32/step_125/metrics.json'),
 row('early_half',root/'evals/early_half/airv32/step_125/metrics.json'),
 row('late_half',root/'evals/late_half/airv32/step_125/metrics.json'),
]
summary={
 'protocol':'full rollout with four replay boundaries: full-uniform baseline versus first-half and last-half location ablation',
 'paper_mapping':'VideoRLVR Early-Step Focus adaptation; matched late-half control added; no claim of paper-faithful efficiency reproduction',
 'selection':'report all arms; primary ARC2 full120 pass@2; no query-label arm selection',
 'rows':rows,
}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

for arm in early_half late_half; do
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$FACTORIAL_RUN/evals/matched_control/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --treatment "$RUN_ROOT/evals/$arm/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/uniform_vs_${arm}_candidate_ranks.json"
done

touch "$RUN_ROOT/EARLY_STEP_FOCUS_RL_COMPLETE"
echo "[$(date -Is)] early-step-focus RL ablation complete"
