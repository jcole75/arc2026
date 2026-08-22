#!/usr/bin/env bash
set -euo pipefail

# Conditional matched DPR training arm. The zero-update support diagnostic is
# the gate; if it passes, train scalar generalized-GRPO and scalar+DPR from the
# same annealed-conjoint source with identical random-boundary sampling.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_srpo_reset_diagnostic_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
DPR_DIAG="${DRM_DPR_DIAG:-$BASE/runs/drm_w2048_conjoint50k_denoising_process_reward_diagnostic_20260810}"
FACTORIAL="${DRM_FACTORIAL:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_dpr_rl_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$DPR_DIAG/DENOISING_PROCESS_REWARD_DIAGNOSTIC_COMPLETE"; do
  echo "[$(date -Is)] waiting for denoising-process-reward diagnostic"
  sleep 60
done
while ! test -f "$FACTORIAL/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for conjoint-by-RL factorial"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$DPR_DIAG/summary.json" "$DPR_DIAG/source.json" \
  "$FACTORIAL/selected_sources.json" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$TRAIN_DATA/train/all__inputs.npy" "$TRAIN_DATA/train/all__labels.npy" \
  "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing DPR RL input: $path" >&2; exit 1; }
done

PROMOTE="$($PY - "$DPR_DIAG/summary.json" <<'PY_GATE'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['status']=='complete' and x['optimizer_updates']==0
print(int(x['promotion_gate']['promote_matched_training_arm']))
PY_GATE
)"
if test "$PROMOTE" != 1; then
  "$PY" - "$DPR_DIAG/summary.json" "$RUN_ROOT/summary.json" <<'PY_SKIP'
import json,sys
x=json.load(open(sys.argv[1]))
out={
  'status':'skipped_by_preregistered_gate',
  'optimizer_updates':0,
  'diagnostic_summary':sys.argv[1],
  'promotion_gate':x['promotion_gate'],
  'metrics':x['metrics'],
}
open(sys.argv[2],'w').write(json.dumps(out,indent=2,sort_keys=True)+'\n')
PY_SKIP
  touch "$RUN_ROOT/DPR_RL_SKIPPED" "$RUN_ROOT/DPR_RL_TERMINAL"
  echo "[$(date -Is)] DPR training skipped by preregistered support gate"
  exit 0
fi

eval "$($PY - "$DPR_DIAG/source.json" <<'PY_SOURCE'
import json,shlex,sys
x=json.load(open(sys.argv[1]))
print('SOURCE='+shlex.quote(x['checkpoint']))
print('SOURCE_CONFIG='+shlex.quote(x['source_config']))
print('SOURCE_SHA='+shlex.quote(x['checkpoint_sha256']))
PY_SOURCE
)"
test -s "$SOURCE" && test -s "$SOURCE_CONFIG"

"$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
train,eval_=map(lambda p:json.load(open(p)),sys.argv[1:])
assert train['num_aug']==0 and eval_['num_aug']==32
expected={
 'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
 'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172},
}
assert train['task_groups']==expected and eval_['task_groups']==expected
PY_DATA

"$PY" -m pytest -q \
  tests/test_drm_rl.py::test_denoising_process_reward_only_refines_positive_outcomes \
  tests/test_drm_rl.py::test_denoising_process_reward_validates_suffix_groups \
  tests/test_train_drm_rl.py::test_collect_rollout_builds_cached_suffix_dpr_credit \
  tests/test_train_drm_rl.py::test_denoising_process_reward_algorithm_name_is_explicit
"$PY" -m py_compile models/drm_rl.py train_drm_rl.py
bash -n scripts/run_gh200_w2048_dpr_rl.sh

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
design=matched scalar generalized GRPO versus scalar plus exact-gated ACL-2026 denoising process reward
diagnostic=$DPR_DIAG/summary.json
diagnostic_gate_passed=true
source=$SOURCE
source_sha256=$SOURCE_SHA
source_selection=query-label-free practical annealed-conjoint source
training_split=758 official support pairs only with dynamic online complete augmentation
query_split=272 official query outputs used only by fixed AIRV-32 evaluation
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
gradient_boundaries=4
gradient_boundary_selection=random_uniform_all
dpr_suffix_branches=3
dpr_coefficient=1.0
dpr_baseline=within-prompt-view full-rollout exact-success mean
dpr_integration=A_total=A_shaped+I[A_exact-mean(A_exact)>0]*R_process
dpr_equation_scope=paper Eq. 5 process reward and Eq. 6 binary-correctness gate; shaped DRM base advantage retained as practical adaptation
sft_coefficient=0.25
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=full ARC-AGI-2 pass@2 treatment minus matched control
inference_input_denoising=false
conjoint_rl_sft_input_corruption=false
conjoint_rl_sft_auxiliary_weight=0
EOF

validate_checkpoint() {
  local arm="$1" expected_coef="$2" checkpoint="$RUN_ROOT/arms/$1/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE" "$SOURCE_SHA" "$expected_coef" <<'PY_CHECKPOINT'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,source_sha,coef=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source and m['optimizer']=='adamw'
assert int(m['steps'])==125 and float(m['learning_rate'])==1e-6
assert m['gradient_boundary_selection']=='random_uniform_all'
assert int(m['gradient_boundaries'])==4
assert float(m['denoising_process_reward_coef'])==float(coef)
assert int(m['denoising_process_branches'])==3
if float(coef)>0:
  assert m['algorithm']=='exact-gated denoising process reward shaped group-relative REINFORCE'
h=hashlib.sha256()
with open(source,'rb') as f:
  for block in iter(lambda:f.read(16<<20),b''): h.update(block)
assert h.hexdigest()==source_sha
p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(p['step'])==125 and int(p['total_steps'])==125
PY_CHECKPOINT
}

train_arm() {
  local arm="$1" coef="$2" out="$RUN_ROOT/arms/$1"
  if validate_checkpoint "$arm" "$coef" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete DPR arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing incomplete DPR arm: $out" >&2; exit 1;
  }
  mkdir -p "$out"
  local -a extra=()
  if test "$coef" != 0; then
    extra+=(--denoising-process-reward-coef "$coef" --denoising-process-branches 3)
  fi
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
      --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform_all \
      --checkpoint-interval "$RL_STEP" --checkpoint-keep 1 \
      --max-grad-norm 1.0 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile \
      "${extra[@]}"
  validate_checkpoint "$arm" "$coef"
}

# Exercise cached recurrent/scratchpad suffix continuation on the real W2048
# checkpoint before committing 250 matched optimizer updates.
if ! test -f "$RUN_ROOT/DPR_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke"
  test ! -e "$smoke/rl_run.json" || {
    echo "refusing incomplete DPR smoke: $smoke" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=disabled \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name "$(basename "$RUN_ROOT")_smoke" \
      --steps 1 --prompt-batch-size 1 --group-size 2 \
      --augmentation-views 1 --augmentation-view-mode full \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 \
      --gradient-boundary-selection random_uniform_all \
      --denoising-process-reward-coef 1.0 --denoising-process-branches 3 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  test -s "$smoke/step_1" && test -s "$smoke/training_metrics.jsonl"
  touch "$RUN_ROOT/DPR_CUDA_SMOKE_COMPLETE"
fi

metrics_valid() {
  local metrics="$1" checkpoint="$2"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
p=Path(sys.argv[1]); x=json.loads(p.read_text()); assert x['checkpoint']==sys.argv[2]
m=x['metrics']
for group in ('arc15_hard100','arc2_full120'):
  for k in (1,2,5,10,32): assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
d=json.loads((p.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())
q=d['queries']; assert len(q)==272
assert Counter(row['task_group'] for row in q)=={'arc15_hard100':100,'arc2_full120':172}
assert len({row['task_name'] for row in q})==220
PY_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="$RUN_ROOT/arms/$1/step_$RL_STEP"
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

train_arm scalar_control 0
train_arm scalar_plus_dpr 1.0
evaluate_arm scalar_control
evaluate_arm scalar_plus_dpr

CONTROL="$RUN_ROOT/evals/scalar_control/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
TREATMENT="$RUN_ROOT/evals/scalar_plus_dpr/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$CONTROL" --treatment "$TREATMENT" \
  --output "$RUN_ROOT/control_vs_dpr_airv32.json" \
  --paired-samples 10000 --seed 820197

"$PY" - "$RUN_ROOT" "$DPR_DIAG/summary.json" <<'PY_SUMMARY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); diagnostic=json.load(open(sys.argv[2])); rows=[]
for arm in ('scalar_control','scalar_plus_dpr'):
 p=root/f'evals/{arm}/airv32/step_125/metrics.json'; x=json.load(open(p)); m=x['metrics']
 rows.append({'arm':arm,'checkpoint':x['checkpoint'],'cell_accuracy':m['all']['accuracy'],
   **{f'{g}/pass@{k}':m[f'ARC/{g}/pass@{k}'] for g in ('arc15_hard100','arc2_full120') for k in (1,2,5,10,32)}})
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
summary={'status':'complete','design':'matched scalar generalized GRPO versus scalar plus DPR',
 'diagnostic_gate':diagnostic['promotion_gate'],'rows':rows,
 'paired_analysis':str(root/'control_vs_dpr_airv32.json'),
 'metrics_sha256':{r['arm']:sha(root/f"evals/{r['arm']}/airv32/step_125/metrics.json") for r in rows}}
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

touch "$RUN_ROOT/DPR_RL_COMPLETE" "$RUN_ROOT/DPR_RL_TERMINAL"
echo "[$(date -Is)] matched DPR RL evaluation complete: $RUN_ROOT/summary.json"
