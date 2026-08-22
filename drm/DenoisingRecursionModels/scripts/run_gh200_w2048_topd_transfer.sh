#!/usr/bin/env bash
set -euo pipefail

# Trace-Based On-Policy Distillation (TOPD) transfer for DRM.  The conjoint
# no-aux post-TTT model is the student; its exact pre-50k source-lineage TTT
# model is the frozen teacher.  This asks whether dense state-matched teacher
# feedback can recover behavior lost during the conjoint 50k treatment without
# using ARC query labels or a reward model.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_topd_transfer_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810}"
CONTROL_EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15hard20_arc2holdout30_eval
CONJOINT_EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
STUDENT="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/step_6250"
STUDENT_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/all_config.yaml"
TEACHER="$CONJOINT_RUN/ttt/source/step_6250"
TEACHER_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
ANNEALED="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
RL_STEP=125
MILESTONES=(25 75 125)
LR_LABELS=(paper_2e7 transfer_1e6)
declare -A LEARNING_RATES=(
  [paper_2e7]=2e-7
  [transfer_1e6]=1e-6
)
RL_SEED=820081
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another TOPD transfer launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

# Start only after the label-free throughput screen has selected the GH200
# inference batch. Older full-suite RL queues are intentionally not a gate:
# iterative selection now uses the fixed 50-task development suite.
while ! test -f "$BATCH_RUN/INFERENCE_BATCH_SCREEN_COMPLETE"; do
  echo "[$(date -Is)] waiting for measured inference batch"
  sleep 60
done

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY - "$BATCH_RUN/summary.json" <<'PY_BATCH'
import json,sys
batch=int(json.load(open(sys.argv[1]))['recommended_inference_batch'])
assert batch in {128,192,256,384,512,768},batch
print(batch)
PY_BATCH
)"
fi

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$STUDENT" "$STUDENT_CONFIG" "$TEACHER" "$TEACHER_CONFIG" \
  "$ANNEALED" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing TOPD input: $path" >&2; exit 1; }
done

PREFLIGHT_FILES=(
  models/drm_rl.py
  train_drm_rl.py
  scripts/audit_rl_training_activity.py
  scripts/run_gh200_w2048_topd_transfer.sh
  tests/test_drm_rl.py
  tests/test_train_drm_rl.py
  tests/test_audit_rl_training_activity.py
)
PREFLIGHT_HASH="$(sha256sum "${PREFLIGHT_FILES[@]}" | sha256sum | awk '{print $1}')"
if ! test -s "$RUN_ROOT/preflight_source.sha256" || \
  ! grep -qx "$PREFLIGHT_HASH" "$RUN_ROOT/preflight_source.sha256"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'topd or dopsd'
  "$PY" -m pytest -q tests/test_audit_rl_training_activity.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py
  bash -n scripts/run_gh200_w2048_topd_transfer.sh
  "$PY" - "$STUDENT_CONFIG" "$TEACHER_CONFIG" "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_PREFLIGHT'
import json,sys,yaml
student=yaml.safe_load(open(sys.argv[1])); teacher=yaml.safe_load(open(sys.argv[2]))
manifest=json.load(open(sys.argv[3]))
assert student['arch']['hidden_size']==teacher['arch']['hidden_size']==2048
assert student['arch']['diffusion_num_inference_steps']==teacher['arch']['diffusion_num_inference_steps']==16
assert student['augment_train'] is True and teacher['augment_train'] is True
assert manifest['num_aug']==0
assert manifest['task_groups']=={
  'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
  'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
PY_PREFLIGHT
  "$PY" - "$EVAL_DATA/eval_suite_manifest.json" <<'PY_EVAL_PREFLIGHT'
import json,sys
manifest=json.load(open(sys.argv[1]))
assert manifest['num_aug']==32
assert manifest['arc2_group_name']=='arc2_holdout30'
assert manifest['arc15_group_name']=='arc15_hard20'
assert manifest['task_groups']['arc2_holdout30']['query_outputs']==50
assert manifest['task_groups']['arc15_hard20']['query_outputs']==20
PY_EVAL_PREFLIGHT
  printf '%s\n' "$PREFLIGHT_HASH" >"$RUN_ROOT/preflight_source.sha256"
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

STUDENT_SHA="$(sha256sum "$STUDENT" | awk '{print $1}')"
TEACHER_SHA="$(sha256sum "$TEACHER" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2607.16872
algorithm=TOPD exact full-vocabulary reverse-KL on trace-aligned student actions
student_checkpoint=$STUDENT
student_checkpoint_sha256=$STUDENT_SHA
teacher_checkpoint=$TEACHER
teacher_checkpoint_sha256=$TEACHER_SHA
teacher_selection=causal pre-conjoint-50k source-lineage TTT control; no query-label selection
reference_evaluations=frozen teacher, exact no-RL student, and practical annealed-conjoint checkpoint on identical dev50 AIRV32 views
teacher_state=forced along exact student partial grids with teacher-owned recurrent latents
trace_filter=accepted sampled token equals final student response token
training_split=758 official support pairs only with dynamic online complete augmentation
evaluation_split=fixed ARC-1.5 hard20 plus ARC-2 holdout30; 70 query outputs
preflight_source_sha256=$PREFLIGHT_HASH
query_labels_used_for_training=false
optimizer=adamw
learning_rate_arms=paper_2e7:2e-7,transfer_1e6:1e-6
paper_learning_rate=2e-7 constant, matching TOPD Table 5
updates=$RL_STEP
prompt_batch=16
group_size=1
student_trajectories_per_update=16
augmentation_views=1
gradient_boundaries=16 including initial action and all native denoising steps
sft_coefficient=0
reward_credit=none
eval_milestones=25,75,125
eval_airv=32
eval_batch=$EVAL_BATCH selected by label-free throughput screen
primary_metric=combined then ARC-2 pass@2 versus exact no-RL conjoint no-aux control on the same dev50 views
EOF

if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/cuda_smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing to overwrite incomplete TOPD CUDA smoke" >&2; exit 1;
  }
  mkdir -p "$smoke"
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$STUDENT_CONFIG" --load-checkpoint "$STUDENT" \
      --topd-teacher-config "$TEACHER_CONFIG" \
      --topd-teacher-checkpoint "$TEACHER" --topd-coef 1 \
      --topd-divergence-mode full_vocab \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name "$(basename "$RUN_ROOT")_cuda_smoke" \
      --steps 1 --prompt-batch-size 16 --group-size 1 \
      --augmentation-views 1 --token-objective topd \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0 \
      --position-coef 0 --entropy-coef 0 \
      --token-temperature 1.0 --position-temperature 0.5 \
      --gradient-boundaries 16 --gradient-boundary-selection uniform \
      --checkpoint-interval 1 --checkpoint-keep 1 \
      --max-grad-norm 1 --seed "$RL_SEED" --disable-compile \
      --wandb-mode disabled
  test -s "$smoke/step_1" && test -s "$smoke/rl_run.json"
  "$PY" - "$smoke/rl_run.json" <<'PY_SMOKE'
import json,math,sys
x=json.load(open(sys.argv[1]))
assert x['token_objective']=='topd'
assert int(x['prompt_batch_size'])==16 and int(x['group_size'])==1
assert int(x['gradient_boundaries'])==16
assert math.isfinite(float(x['learning_rate']))
PY_SMOKE
  touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
fi

validate_checkpoint() {
  local label="$1" step="$2" expected_lr="$3"
  # Separate locals: under `set -u`, same-line `local a=... b=$a` can leave $a unbound.
  local arm_dir="$RUN_ROOT/arms/$label"
  local checkpoint="$arm_dir/step_$step"
  local activity_audit="$arm_dir/activity_audit_step_$step.json"
  test -s "$checkpoint" && test -s "$arm_dir/rl_run.json" || return 1
  "$PY" - "$arm_dir/rl_run.json" "$STUDENT" "$STUDENT_SHA" \
    "$TEACHER" "$TEACHER_SHA" "$expected_lr" <<'PY_VALIDATE'
import hashlib,json,sys
metadata,student,student_sha,teacher,teacher_sha,expected_lr=sys.argv[1:]
m=json.load(open(metadata))
assert m['algorithm'].startswith('trace-based on-policy distillation')
assert m['load_checkpoint']==student
assert m['topd_teacher_checkpoint']==teacher
assert m['token_objective']=='topd'
assert float(m['topd_coef'])==1.0
assert int(m['gradient_boundaries'])==16
assert int(m['prompt_batch_size'])==16 and int(m['group_size'])==1
assert int(m['augmentation_views'])==1
assert m['optimizer']=='adamw' and float(m['learning_rate'])==float(expected_lr)
assert float(m['sft_coef'])==float(m['position_coef'])==float(m['entropy_coef'])==0
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(16<<20),b''): h.update(block)
 return h.hexdigest()
assert sha(student)==student_sha and sha(teacher)==teacher_sha
PY_VALIDATE
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$STUDENT" --checkpoint "$checkpoint" \
    --metadata "$arm_dir/rl_run.json" \
    --metrics "$arm_dir/training_metrics.jsonl" --objective topd \
    --expected-checkpoint-step "$step" --expected-total-steps "$RL_STEP" \
    --frozen-key-fragment input_denoiser --output "$activity_audit"
}

train_arm() {
  local label="$1" learning_rate="$2"
  local arm_dir="$RUN_ROOT/arms/$label"
  mkdir -p "$arm_dir"
  if ! validate_checkpoint "$label" "$RL_STEP" "$learning_rate" 2>/dev/null; then
    test ! -e "$arm_dir/rl_run.json" || {
      echo "refusing to overwrite incomplete TOPD arm $label" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
        --source-config "$STUDENT_CONFIG" --load-checkpoint "$STUDENT" \
        --topd-teacher-config "$TEACHER_CONFIG" \
        --topd-teacher-checkpoint "$TEACHER" --topd-coef 1 \
        --topd-divergence-mode full_vocab \
        --data-path "$TRAIN_DATA" --output-dir "$arm_dir" \
        --run-name "$(basename "$RUN_ROOT")_$label" \
        --steps "$RL_STEP" --prompt-batch-size 16 --group-size 1 \
        --augmentation-views 1 --token-objective topd \
        --optimizer adamw --learning-rate "$learning_rate" --sft-coef 0 \
        --position-coef 0 --entropy-coef 0 \
        --token-temperature 1.0 --position-temperature 0.5 \
        --gradient-boundaries 16 --gradient-boundary-selection uniform \
        --checkpoint-interval 25 --checkpoint-keep 5 \
        --max-grad-norm 1 --seed "$RL_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$label" "$step" "$learning_rate"
  done
}

for label in "${LR_LABELS[@]}"; do
  train_arm "$label" "${LEARNING_RATES[$label]}"
done

evaluate_checkpoint_at() {
  local label="$1" step="$2" checkpoint="$3" config="$4"
  # Separate locals: under `set -u`, same-line `local a=... b=$a` can leave $a unbound.
  local out="$RUN_ROOT/evals/$label/airv32"
  local metrics="$out/step_$step/metrics.json"
  if test -s "$metrics"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$config" --checkpoint "$checkpoint" \
    --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
    eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,10,32]"
  test -s "$metrics"
}
evaluate_checkpoint_at frozen_teacher_reference 6250 "$TEACHER" "$CONTROL_EVAL_CONFIG"
evaluate_checkpoint_at no_rl_control 6250 "$STUDENT" "$CONJOINT_EVAL_CONFIG"
evaluate_checkpoint_at annealed_practical_reference 6250 "$ANNEALED" "$CONJOINT_EVAL_CONFIG"
for label in "${LR_LABELS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    evaluate_checkpoint_at "topd_$label" "$step" \
      "$RUN_ROOT/arms/$label/step_$step" "$CONJOINT_EVAL_CONFIG"
  done
done

CONTROL_DIAGNOSTICS="$RUN_ROOT/evals/no_rl_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
compare_to_control() {
  local label="$1" step="$2"
  local treatment="$RUN_ROOT/evals/$label/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
  local output="$RUN_ROOT/analysis/paired_ranks/no_rl_vs_${label}_step${step}.json"
  test -s "$CONTROL_DIAGNOSTICS" && test -s "$treatment"
  if ! test -s "$output"; then
    mkdir -p "$(dirname "$output")"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$CONTROL_DIAGNOSTICS" --treatment "$treatment" \
      --output "$output" --paired-samples 20000 --seed "$EVAL_SEED"
  fi
}
compare_to_control frozen_teacher_reference 6250
compare_to_control annealed_practical_reference 6250
for label in "${LR_LABELS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    compare_to_control "topd_$label" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def row(name,m,step):
 return {'arm':name,'step':step,
  **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
  'arc15_pass@2':m['ARC/arc15_hard20/pass@2'],
  'arc2_pass@2':m['ARC/arc2_holdout30/pass@2'],
  'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')}
teacher=json.load(open(root/'evals/frozen_teacher_reference/airv32/step_6250/metrics.json'))['metrics']
control=json.load(open(root/'evals/no_rl_control/airv32/step_6250/metrics.json'))['metrics']
annealed=json.load(open(root/'evals/annealed_practical_reference/airv32/step_6250/metrics.json'))['metrics']
rows=[
 row('frozen_teacher_reference',teacher,0),
 row('no_rl_control',control,0),
 row('annealed_practical_reference',annealed,0),
]
for label in ('paper_2e7','transfer_1e6'):
 for step in (25,75,125):
  m=json.load(open(root/f'evals/topd_{label}/airv32/step_{step}/metrics.json'))['metrics']
  rows.append(row(f'topd_{label}',m,step))
summary={'protocol':'TOPD transfer from causal source-lineage teacher to conjoint no-aux student',
 'references':'teacher upper bound, exact no-RL student, and practical annealed-conjoint checkpoint use identical dev50 AIRV32 views',
 'selection':'report all prespecified steps; no winner-only filtering','rows':rows}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/TOPD_TRANSFER_COMPLETE"
echo "[$(date -Is)] TOPD transfer complete"
