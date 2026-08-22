#!/usr/bin/env bash
set -euo pipefail

# RLTT-inspired inner-recurrence credit for the post-TTT width-2048 DRM.
# The already matched conjoint-factorial scalar-GRPO arm is reused as the
# terminal-only control. This launcher trains only the uniform loop-credit
# treatment, avoiding a duplicate control and keeping the initial gate small.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_rltt_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
PREREQUISITE="${DRM_RLTT_PREREQUISITE:-$BASE/runs/drm_w2048_source_high_oracle_lp_reg_rl_20260810/LP_REG_RL_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_rltt_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
SOURCE="$CONJOINT_RUN/ttt/matched_control/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/matched_control/all_config.yaml"
CONTROL_METRICS="$FACTORIAL_RUN/evals/matched_control/airv32/step_125/metrics.json"
CONTROL_DIAGNOSTICS="$FACTORIAL_RUN/evals/matched_control/airv32/step_125/evaluators/ARC/candidate_diagnostics.json"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT/arm" "$RUN_ROOT/eval" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another RLTT launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$PREREQUISITE"; do
  echo "[$(date -Is)] waiting for serialized RLTT prerequisite"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE" "$SOURCE_CONFIG" "$CONTROL_METRICS" \
  "$CONTROL_DIAGNOSTICS" "$TRAIN_DATA/eval_suite_manifest.json" \
  "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing RLTT input: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q \
    tests/test_drm_rl.py::test_latent_loop_action_log_prob_weights_every_recurrence \
    tests/test_train_drm_rl.py::test_latent_loop_policy_replay_backpropagates_every_inner_loop
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py \
    train_drm_rl.py
  bash -n scripts/run_gh200_w2048_rltt.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2602.10520
design=matched scalar generalized-GRPO control versus RLTT-style uniform inner-loop credit
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
source_pretraining_step=1650000 matched ordinary 50k continuation
source_ttt_updates=6250
source_ttt_examples=100000 dynamic online complete augmentation
training_split=758 official support pairs only
evaluation_split=ARC-1.5 hard100 plus full ARC-AGI-2, 272 query outputs
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2 complete online views
gradient_boundaries=4
latent_loop_credit_coefficient=1.0
latent_loop_weighting=uniform
latent_loop_scope=every differentiable inner recurrence plus terminal write recurrence
rollout_sampling=unchanged final recurrence action distribution
position_policy=terminal recurrence only
reference_anchor=matched supervised coefficient 0.25; no per-loop frozen-reference KL
primary_metric=combined full-suite pass@2 versus exact matched factorial control
EOF

validate_checkpoint() {
  local checkpoint="$RUN_ROOT/arm/step_$RL_STEP"
  test -s "$checkpoint" && test -s "$RUN_ROOT/arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arm/rl_run.json" "$SOURCE" \
    "$SOURCE_SHA" <<'PY_VALIDATE'
import hashlib,json,math,sys,torch
from pathlib import Path
checkpoint,metadata_path,source,source_sha=sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint']==source and int(metadata['steps'])==125
assert metadata['optimizer']=='adamw' and float(metadata['learning_rate'])==1e-6
assert metadata['token_objective']=='reinforce' and int(metadata['policy_epochs'])==1
assert metadata['reinforce_token_normalization']=='boundary_mean'
assert float(metadata['latent_loop_credit_coef'])==1
assert metadata['latent_loop_weighting']=='uniform'
assert float(metadata['latent_loop_progressive_alpha'])==1
assert float(metadata['sft_coef'])==0.25
h=hashlib.sha256()
with open(source,'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
assert h.hexdigest()==source_sha
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==125 and int(payload['total_steps'])==125
rows=[json.loads(line) for line in open(Path(metadata_path).parent/'training_metrics.jsonl')]
assert len(rows)==125 and rows[-1]['step']==125
for row in rows:
    assert float(row['rl/latent_loop_count']) >= 2
    assert 0 < float(row['rl/latent_loop_terminal_weight']) < 1
    assert math.isfinite(float(row['rl/latent_loop_policy_loss']))
PY_VALIDATE
}

if ! validate_checkpoint 2>/dev/null; then
  test ! -e "$RUN_ROOT/arm/rl_run.json" || {
    echo "refusing to overwrite incomplete RLTT arm" >&2
    exit 1
  }
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/arm" \
      --run-name "$(basename "$RUN_ROOT")_uniform" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1 --generalization-advantage-coef 1 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 \
      --latent-loop-credit-coef 1 --latent-loop-weighting uniform \
      --latent-loop-progressive-alpha 1 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
fi
validate_checkpoint

CHECKPOINT="$RUN_ROOT/arm/step_$RL_STEP"
METRICS="$RUN_ROOT/eval/step_$RL_STEP/metrics.json"
if ! test -s "$METRICS"; then
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$CHECKPOINT" --output-dir "$RUN_ROOT/eval" \
      --step "$RL_STEP" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
fi

"$PY" - "$METRICS" "$CHECKPOINT" <<'PY_METRICS'
import json,math,sys
from collections import Counter
from pathlib import Path
path=Path(sys.argv[1]); payload=json.loads(path.read_text())
assert payload['checkpoint']==sys.argv[2] and int(payload['step'])==125
metrics=payload['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,32):
        assert math.isfinite(float(metrics[f'ARC/{group}/pass@{k}']))
queries=json.loads((path.parent/'evaluators/ARC/candidate_diagnostics.json').read_text())['queries']
assert len(queries)==272
assert Counter(row['task_group'] for row in queries)=={
    'arc15_hard100':100,'arc2_full120':172
}
PY_METRICS

"$PY" scripts/compare_arc_candidate_ranks.py \
  --control "$CONTROL_DIAGNOSTICS" \
  --treatment "$RUN_ROOT/eval/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json" \
  --output "$RUN_ROOT/analysis/control_vs_rltt_candidate_ranks.json"

"$PY" - "$CONTROL_METRICS" "$METRICS" "$RUN_ROOT/summary.json" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
control_path,treatment_path,output=map(Path,sys.argv[1:])
def row(name,path):
    payload=json.loads(path.read_text()); metrics=payload['metrics']
    return {
        'arm':name,'checkpoint':payload['checkpoint'],
        'combined':{f'pass@{k}':metrics[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
        'arc15_hard100':{f'pass@{k}':metrics[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
        'arc2_full120':{f'pass@{k}':metrics[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)},
        'cell_accuracy':metrics['all']['accuracy'],
        'shape_accuracy':metrics['all'].get('shape_accuracy'),
    }
summary={
    'protocol':'RLTT-style uniform inner-recurrence credit versus exact matched scalar generalized-GRPO control',
    'paper_mapping':'same terminal action and reward; shared LM head scores every retained inner loop; matched SFT replaces paper per-loop reference KL',
    'selection':'report both arms; primary combined pass@2, then pass@1/pass@5 and ARC2 pass@2',
    'rows':[row('scalar_grpo_control',control_path),row('rltt_uniform',treatment_path)],
}
output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

touch "$RUN_ROOT/RLTT_COMPLETE"
echo "[$(date -Is)] RLTT inner-recurrence credit pilot complete"
