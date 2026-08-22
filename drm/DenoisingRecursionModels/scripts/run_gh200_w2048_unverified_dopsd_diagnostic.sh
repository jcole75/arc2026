#!/usr/bin/env bash
set -euo pipefail

# Matched diagnostic of dOPSD verifier density after the strict-exact fix.
# This is intentionally serialized behind the current self-aware scheduler run.
# The historical "verified" arm used content-only equality and is retained only
# as contaminated context; all three new arms start from the same checkpoint.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_dopsd_unverified_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
TOPD_RUN="$BASE/runs/drm_w2048_conjoint_noaux_topd_source_teacher_20260810"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint50k_self_aware_scheduler_rl_20260810/SELF_AWARE_SCHEDULER_RL_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint_noaux_strict_verifier_dopsd_20260811}"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL_DATA="$BASE/data/arc15_hard20_arc2_holdout30_aug32_seed20260810"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15hard20_arc2holdout30_eval
FULL_EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
FULL_EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/all_config.yaml"
SOURCE_REPORT="$CONJOINT_RUN/ttt/input_denoising_lite_no_aux/finetune_report.json"
CONTROL_DIAGNOSTICS="$TOPD_RUN/evals/no_rl_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
FULL_CONTROL_DIAGNOSTICS="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_no_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
STEPS=125
MILESTONES=(25 75 125)
VERIFIERS=(exact cell_validity none)
TRAIN_SEED=820082
EVAL_SEED=20260810
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/analysis" "$RUN_ROOT/wandb" \
  "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another unverified-dOPSD launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for its CUDA context to exit"
  sleep 10
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json" \
  "$FULL_EVAL_DATA/eval_suite_manifest.json" "$SOURCE_REPORT" \
  "$CONTROL_DIAGNOSTICS" "$FULL_CONTROL_DIAGNOSTICS"; do
  test -s "$path" || { echo "missing unverified-dOPSD input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'dopsd or rollout_batch_arguments'
  "$PY" -m pytest -q tests/test_audit_dopsd_verifier_arm.py
  "$PY" -m pytest -q tests/test_audit_ttt_eval_lineage.py
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py \
    scripts/audit_dopsd_verifier_arm.py scripts/audit_ttt_eval_lineage.py
  bash -n scripts/run_gh200_w2048_unverified_dopsd_diagnostic.sh
  "$PY" scripts/audit_ttt_eval_lineage.py \
    --training-artifact "$SOURCE_REPORT" \
    --eval-data-root "$FULL_EVAL_DATA" \
    --output "$RUN_ROOT/ttt_eval_lineage_audit.json"
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
purpose=measure evaluator-decoded-exact dOPSD sparsity against padding-safe soft and unverified controls
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
training_split=758 official support pairs only with dynamic online complete augmentation
query_labels_used_for_training=false
historical_content_only_verifier=contaminated and excluded from causal comparison
optimizer=adamw
learning_rate=1e-6
updates=$STEPS
prompt_batch=16
group_size=1
augmentation_views=1
objective=dopsd symmetric JSD beta 0.5
verifiers=decoded_exact,cell_validity,none
exact_reward_mode=decoded
cell_validity_weight=squared cell accuracy times one minus invalid fraction
none_weight=all eligible future-state support rows weighted one
sft_coefficient=0
milestones=${MILESTONES[*]}
evaluation=fixed ARC-1.5 hard20 plus ARC-2 holdout30 AIRV32
selection=all milestones reported; no winner-only filtering
full_confirmation=all three prespecified terminal step-125 arms on ARC-1.5 hard100 plus ARC-2 full120 AIRV32
full_confirmation_selection=none; dev50 labels do not select an arm or milestone
EOF

validate_checkpoint() {
  local verifier="$1" step="$2"
  local arm="$RUN_ROOT/arms/$verifier"
  local checkpoint="$arm/step_$step" audit="$arm/activity_audit_step_$step.json"
  test -s "$checkpoint" && test -s "$arm/rl_run.json" || return 1
  "$PY" - "$arm/rl_run.json" "$SOURCE" "$SOURCE_SHA" "$verifier" <<'PY_VALIDATE'
import hashlib,json,sys
m=json.load(open(sys.argv[1])); source,expected_sha,verifier=sys.argv[2:]
algorithm={'exact':'verified','cell_validity':'soft-verified','none':'unverified'}[verifier]
assert m['algorithm']==f'{algorithm} trajectory-derived on-policy self-distillation'
assert m['load_checkpoint']==source and m['token_objective']=='dopsd'
assert m['exact_reward_mode']=='decoded'
assert m['exact_reward_semantics']==(
 'evaluator_maximum_color_rectangle_at_augmented_output_origin')
semantics={
 'exact':'exact_support_output',
 'cell_validity':'squared_cell_accuracy_times_spatial_validity',
 'none':'none_all_eligible_support_rows',
}[verifier]
assert m['dopsd_verifier']==semantics
assert float(m['dopsd_coef'])==1 and float(m['dopsd_jsd_beta'])==0.5
assert float(m['dopsd_mask_threshold'])==0.5
assert int(m['prompt_batch_size'])==16 and int(m['group_size'])==1
assert int(m['augmentation_views'])==1
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert float(m['sft_coef'])==float(m['position_coef'])==float(m['entropy_coef'])==0
h=hashlib.sha256()
with open(source,'rb') as f:
 for block in iter(lambda:f.read(16<<20),b''): h.update(block)
assert h.hexdigest()==expected_sha
PY_VALIDATE
  "$PY" scripts/audit_dopsd_verifier_arm.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$arm/rl_run.json" \
    --metrics "$arm/training_metrics.jsonl" --verifier "$verifier" \
    --expected-checkpoint-step "$step" --expected-total-steps "$STEPS" \
    --frozen-key-fragment input_denoiser --output "$audit"
}

train_arm() {
  local verifier="$1"
  local arm="$RUN_ROOT/arms/$verifier"
  if ! validate_checkpoint "$verifier" "$STEPS" 2>/dev/null; then
    test ! -e "$arm/rl_run.json" || {
      echo "refusing to overwrite incomplete dOPSD arm: $verifier" >&2; exit 1;
    }
    mkdir -p "$arm"
    env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$arm" \
        --run-name "$(basename "$RUN_ROOT")_$verifier" \
        --steps "$STEPS" --prompt-batch-size 16 --group-size 1 \
        --augmentation-views 1 --token-objective dopsd \
        --dopsd-verifier "$verifier" --dopsd-coef 1 \
        --exact-reward-mode decoded \
        --dopsd-mask-threshold 0.5 --dopsd-jsd-beta 0.5 \
        --optimizer adamw --learning-rate 1e-6 \
        --sft-coef 0 --position-coef 0 --entropy-coef 0 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 1 --checkpoint-interval 25 --checkpoint-keep 5 \
        --max-grad-norm 1 --seed "$TRAIN_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL --wandb-mode online
  fi
  for step in "${MILESTONES[@]}"; do validate_checkpoint "$verifier" "$step"; done
}
for verifier in "${VERIFIERS[@]}"; do train_arm "$verifier"; done

evaluate_one() {
  local verifier="$1" step="$2"
  local checkpoint="$RUN_ROOT/arms/$verifier/step_$step"
  local out="$RUN_ROOT/evals/$verifier/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  test -s "$metrics"
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$CONTROL_DIAGNOSTICS" \
    --treatment "$out/step_$step/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/analysis/control_vs_${verifier}_step${step}.json" \
    --paired-samples 20000 --seed "$EVAL_SEED"
}
for verifier in "${VERIFIERS[@]}"; do
  for step in "${MILESTONES[@]}"; do evaluate_one "$verifier" "$step"; done
done

evaluate_full_one() {
  local verifier="$1" step=125
  local checkpoint="$RUN_ROOT/arms/$verifier/step_$step"
  local out="$RUN_ROOT/full_evals/$verifier/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! test -s "$metrics"; then
    mkdir -p "$out"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$FULL_EVAL_CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$FULL_EVAL_DATA]" "data_paths_test=[$FULL_EVAL_DATA]" \
      eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  test -s "$metrics"
  "$PY" - "$out/step_$step/evaluators/ARC/candidate_diagnostics.json" <<'PY_FULL_COVERAGE'
import json,sys
x=json.load(open(sys.argv[1])); q=x['queries']; assert len(q)==272
counts={name:sum(item['task_name'].startswith(name+'::') for item in q)
        for name in ('arc15_hard100','arc2_full120')}
assert counts=={'arc15_hard100':100,'arc2_full120':172},counts
PY_FULL_COVERAGE
  "$PY" scripts/compare_arc_candidate_ranks.py \
    --control "$FULL_CONTROL_DIAGNOSTICS" \
    --treatment "$out/step_$step/evaluators/ARC/candidate_diagnostics.json" \
    --output "$RUN_ROOT/analysis/full_control_vs_${verifier}_step${step}.json" \
    --paired-samples 100000 --seed "$EVAL_SEED"
}
for verifier in "${VERIFIERS[@]}"; do evaluate_full_one "$verifier"; done
touch "$RUN_ROOT/FULL_GPU_EVALUATIONS_COMPLETE"

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
rows=[]
for kind,base,steps in (
 ('strict_exact',root/'evals/exact/airv32',(25,75,125)),
 ('cell_validity',root/'evals/cell_validity/airv32',(25,75,125)),
 ('unverified',root/'evals/none/airv32',(25,75,125)),
):
 for step in steps:
  x=json.load(open(base/f'step_{step}/metrics.json')); m=x['metrics']
  rows.append({'arm':kind,'step':step,
   **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
   'arc15_pass@2':m['ARC/arc15_hard20/pass@2'],
   'arc2_pass@2':m['ARC/arc2_holdout30/pass@2'],
   'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
payload={'schema_version':1,'status':'complete',
 'protocol':'strict-exact, cell-validity soft-verified, and unverified symmetric-JSD dOPSD; matched source, seed, compute, and dev50 AIRV32',
 'historical_content_only_exact_excluded':True,
 'query_labels_used_for_training':False,
 'selection':'all prespecified milestones reported; diagnostic only','rows':rows}
full_rows=[]
for arm in ('exact','cell_validity','none'):
 x=json.load(open(root/f'full_evals/{arm}/airv32/step_125/metrics.json')); m=x['metrics']
 full_rows.append({'arm':arm,'step':125,
  **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc15_pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
  **{f'arc2_pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
  'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
payload['full_suite']={
 'suite':'ARC-1.5 hard100 plus ARC-2 full120','airv':32,
 'selection':'none; every prespecified terminal arm evaluated','rows':full_rows}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/UNVERIFIED_DOPSD_COMPLETE"
echo "[$(date -Is)] unverified-dOPSD diagnostic complete"
