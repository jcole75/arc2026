#!/usr/bin/env bash
set -euo pipefail

# Matched current-source dOPSD follow-up to TOPD.  It starts from the same
# conjoint no-aux post-TTT checkpoint and uses the same trajectory budget, but
# learns only from detached future states on support rollouts that finish
# exactly correct.  TOPD's no-RL metrics are reused rather than recomputed.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_topd_transfer_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
TOPD_RUN="${DRM_TOPD_RUN:-$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint_noaux_current_dopsd_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810}"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/all_config.yaml"
STEPS=125
MILESTONES=(25 75 125)
DIVERGENCE_LABELS=(paper_forward_kl symmetric_jsd)
declare -A DIVERGENCE_BETAS=(
  [paper_forward_kl]=0
  [symmetric_jsd]=0.5
)
TRAIN_SEED=820082
EVAL_SEED=20260810
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another current-source dOPSD launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$TOPD_RUN/TOPD_TRANSFER_COMPLETE"; do
  echo "[$(date -Is)] waiting for matched TOPD completion"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json" \
  "$TOPD_RUN/summary.json" \
  "$TOPD_RUN/evals/no_rl_control/airv32/step_6250/metrics.json"; do
  test -s "$path" || { echo "missing current-source dOPSD input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'dopsd or rollout_batch_arguments or current_dopsd'
  "$PY" -m pytest -q tests/test_audit_rl_training_activity.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_rl_training_activity.py
  bash -n scripts/run_gh200_w2048_current_dopsd.sh
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_PREFLIGHT'
import json,sys
train=json.load(open(sys.argv[1])); evaluation=json.load(open(sys.argv[2]))
assert train['num_aug']==0
assert train['task_groups']=={
  'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
  'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert evaluation['num_aug']==32
assert evaluation['arc15_group_name']=='arc15_hard20'
assert evaluation['arc2_group_name']=='arc2_holdout30'
assert evaluation['task_groups']['arc15_hard20']['query_outputs']==20
assert evaluation['task_groups']['arc2_holdout30']['query_outputs']==50
PY_PREFLIGHT
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2607.04428
algorithm=verified trajectory-derived on-policy future-state self-distillation
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
matched_topd_run=$TOPD_RUN
training_split=758 official support pairs only with dynamic online complete augmentation
evaluation_split=fixed ARC-1.5 hard20 plus ARC-2 holdout30; 70 query outputs
query_labels_used_for_training=false
optimizer=adamw
learning_rate=1e-6
updates=$STEPS
prompt_batch=16
group_size=1
student_trajectories_per_update=16
augmentation_views=1
dopsd_mask_threshold=0.5
dopsd_divergence_arms=paper_forward_kl:beta0,symmetric_jsd:beta0.5
paper_default_divergence=forward KL at beta 0
sft_coefficient=0
eval_milestones=25,75,125
eval_airv=32
eval_batch=$EVAL_BATCH selected by label-free throughput screen
control_evaluation=reuse exact TOPD no-RL control on identical dev50 views
selection=report every prespecified milestone; no winner-only filtering
EOF

validate_checkpoint() {
  local label="$1" step="$2" expected_beta="$3"
  # Separate locals: under `set -u`, same-line `local a=... b=$a` can leave $a unbound.
  local arm_dir="$RUN_ROOT/arms/$label"
  local checkpoint="$arm_dir/step_$step"
  local activity_audit="$arm_dir/activity_audit_step_$step.json"
  test -s "$checkpoint" && test -s "$arm_dir/rl_run.json" || return 1
  "$PY" - "$arm_dir/rl_run.json" "$SOURCE" "$SOURCE_SHA" \
    "$expected_beta" <<'PY_VALIDATE'
import hashlib,json,sys
metadata,source,source_sha,expected_beta=sys.argv[1:]
m=json.load(open(metadata))
assert m['algorithm']=='verified trajectory-derived on-policy self-distillation'
assert m['load_checkpoint']==source and m['token_objective']=='dopsd'
assert float(m['dopsd_coef'])==1 and float(m['dopsd_jsd_beta'])==float(expected_beta)
assert float(m['dopsd_mask_threshold'])==0.5
assert int(m['prompt_batch_size'])==16 and int(m['group_size'])==1
assert int(m['augmentation_views'])==1
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert float(m['sft_coef'])==float(m['position_coef'])==float(m['entropy_coef'])==0
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(16<<20),b''): h.update(block)
 return h.hexdigest()
assert sha(source)==source_sha
PY_VALIDATE
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$arm_dir/rl_run.json" \
    --metrics "$arm_dir/training_metrics.jsonl" --objective dopsd \
    --expected-checkpoint-step "$step" --expected-total-steps "$STEPS" \
    --frozen-key-fragment input_denoiser --output "$activity_audit"
}

train_arm() {
  local label="$1" beta="$2"
  local arm_dir="$RUN_ROOT/arms/$label"
  mkdir -p "$arm_dir"
  if ! validate_checkpoint "$label" "$STEPS" "$beta" 2>/dev/null; then
    test ! -e "$arm_dir/rl_run.json" || {
      echo "refusing to overwrite incomplete current-source dOPSD arm $label" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$arm_dir" \
        --run-name "$(basename "$RUN_ROOT")_$label" \
        --steps "$STEPS" --prompt-batch-size 16 --group-size 1 \
        --augmentation-views 1 --token-objective dopsd \
        --dopsd-coef 1 --dopsd-mask-threshold 0.5 --dopsd-jsd-beta "$beta" \
        --optimizer adamw --learning-rate 1e-6 --sft-coef 0 \
        --position-coef 0 --entropy-coef 0 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 1 --checkpoint-interval 25 --checkpoint-keep 5 \
        --max-grad-norm 1 --seed "$TRAIN_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$label" "$step" "$beta"
  done
}

for label in "${DIVERGENCE_LABELS[@]}"; do
  train_arm "$label" "${DIVERGENCE_BETAS[$label]}"
done

evaluate_one() {
  local label="$1" step="$2"
  local checkpoint="$RUN_ROOT/arms/$label/step_$step"
  # Separate locals: under `set -u`, same-line `local a=... b=$a` can leave $a unbound.
  local out="$RUN_ROOT/evals/dopsd_$label/airv32"
  local metrics="$out/step_$step/metrics.json"
  if test -s "$metrics"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
    --config-name "$EVAL_CONFIG" --checkpoint "$checkpoint" \
    --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
    "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
    eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
    "evaluators.0.pass_Ks=[1,2,5,10,32]"
  test -s "$metrics"
}
for label in "${DIVERGENCE_LABELS[@]}"; do
  for step in "${MILESTONES[@]}"; do evaluate_one "$label" "$step"; done
done

CONTROL_DIAGNOSTICS="$TOPD_RUN/evals/no_rl_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
for label in "${DIVERGENCE_LABELS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    treatment="$RUN_ROOT/evals/dopsd_$label/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
    output="$RUN_ROOT/analysis/paired_ranks/no_rl_vs_dopsd_${label}_step${step}.json"
    test -s "$CONTROL_DIAGNOSTICS" && test -s "$treatment"
    if ! test -s "$output"; then
      "$PY" scripts/compare_arc_candidate_ranks.py \
        --control "$CONTROL_DIAGNOSTICS" --treatment "$treatment" \
        --output "$output" --paired-samples 20000 --seed "$EVAL_SEED"
    fi
  done
done

"$PY" - "$RUN_ROOT" "$TOPD_RUN" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,topd=map(Path,sys.argv[1:])
summary=json.load(open(topd/'summary.json'))
rows=list(summary['rows'])
for label in ('paper_forward_kl','symmetric_jsd'):
 for step in (25,75,125):
  m=json.load(open(root/f'evals/dopsd_{label}/airv32/step_{step}/metrics.json'))['metrics']
  rows.append({'arm':f'dopsd_{label}','step':step,
   **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
   'arc15_pass@2':m['ARC/arc15_hard20/pass@2'],
   'arc2_pass@2':m['ARC/arc2_holdout30/pass@2'],
   'cell_accuracy':m['all']['accuracy'],
   'shape_accuracy':m['all'].get('shape_accuracy')})
out={'protocol':'matched no-RL, TOPD, and verified future-state dOPSD on dev50',
 'selection':'all prespecified steps reported; no winner-only filtering','rows':rows}
(root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/DOPSD_CURRENT_COMPLETE"
echo "[$(date -Is)] current-source dOPSD complete"
