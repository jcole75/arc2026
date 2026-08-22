#!/usr/bin/env bash
set -euo pipefail

# Compare the conventional generalized-GRPO update with a LightningRL-inspired
# ARC adaptation.  Exact-grid and dense shape/cell rewards are normalized
# independently before being combined, and exact rollouts receive a small
# token-NLL anchor.  This is a matched follow-on to the prespecified 2x2
# conjoint transfer factorial; it never selects a source from query accuracy.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_lightning_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FACTORIAL_RUN="${DRM_FACTORIAL_RUN:-$BASE/runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_lightning_decoupled_rl_20260810}"
TRAIN_DATA="${DRM_TRAIN_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808}"
EVAL_DATA="${DRM_EVAL_DATA:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808}"
CONTROL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc15_arc2full_eval
CONJOINT_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEP=125
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192

mkdir -p "$RUN_ROOT" "$RUN_ROOT/arms" "$RUN_ROOT/evals" \
  "$RUN_ROOT/torchinductor_cache" "$RUN_ROOT/wandb"
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$FACTORIAL_RUN/CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE"; do
  echo "[$(date -Is)] waiting for conventional conjoint-by-RL factorial"
  sleep 60
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$CONJOINT_RUN/combined_summary.json" \
  "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$FACTORIAL_RUN/selected_sources.json" \
  "$FACTORIAL_RUN/interaction_summary.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$TRAIN_DATA/train/all__inputs.npy" \
  "$TRAIN_DATA/train/all__labels.npy" "$EVAL_DATA/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing LightningRL input: $path" >&2; exit 1; }
done

eval "$("$PY" - "$FACTORIAL_RUN/selected_sources.json" <<'PY_SOURCES'
import json, shlex, sys
sources={row['arm']:row for row in json.load(open(sys.argv[1]))['sources']}
for shell_name, arm in (
    ('CONTROL_SOURCE','matched_control'),
    ('CONJOINT_SOURCE','input_denoising_lite_annealed_aux'),
):
    row=sources[arm]
    print(shell_name+'='+shlex.quote(row['checkpoint']))
    print(shell_name+'_CONFIG='+shlex.quote(row['source_config']))
    print(shell_name+'_SHA='+shlex.quote(row['checkpoint_sha256']))
PY_SOURCES
)"

"$PY" - "$CONJOINT_RUN/ttt_data_separation_audit.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" <<'PY_PROVENANCE'
import json, sys
audit=json.load(open(sys.argv[1])); manifest=json.load(open(sys.argv[2]))
assert audit['status']=='pass'
assert audit['adaptation_split']=='train'
assert audit['adaptation_test_set_mode'] is False
assert audit['query_labels_loaded_by_adaptation'] is False
assert audit['train_rows']==758 and audit['test_query_rows']==272
assert manifest['num_aug']==0
PY_PROVENANCE

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
design=matched LightningRL-inspired decoupled-reward follow-on for both factorial sources
source_selection=query-label-free; both prespecified sources always retained
control_source=$CONTROL_SOURCE
control_source_sha256=$CONTROL_SOURCE_SHA
conjoint_source=$CONJOINT_SOURCE
conjoint_source_sha256=$CONJOINT_SOURCE_SHA
training_split=758 official support pairs only; dynamic online complete augmentation
query_split=272 official query outputs used only by fixed AIRV-32 evaluation
optimizer=adamw
learning_rate=1e-6
rl_steps=$RL_STEP
prompt_batch=8
group_size=4
augmentation_views=2
logical_rollouts_per_update=64
reward_credit=exact and dense shape/cell/invalid normalized independently, summed, then globally normalized
correct_trajectory_nll_coefficient=0.1
dynamic_group_filtering=false; DRM lacks learned variable parallelism throughput action
reference_kl=false; matched frozen-source SFT coefficient is retained instead
sft_coefficient=0.25
gradient_boundaries=4
rl_seed=$RL_SEED
eval_seed=$EVAL_SEED
primary_metric=ARC-AGI-2 pass@2 versus both no-RL and conventional-RL matched controls
inference_input_denoising=false
conjoint_rl_sft_input_corruption=false
conjoint_rl_sft_auxiliary_weight=0
EOF

validate_rl_checkpoint() {
  local arm="$1" source="$2" source_sha="$3"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$RL_STEP"
  test -s "$checkpoint" || return 1
  test -s "$RUN_ROOT/arms/$arm/rl_run.json" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$source" "$source_sha" "$RL_STEP" "$TRAIN_DATA" <<'PY_VALIDATE_RL'
import hashlib,json,sys,torch
checkpoint,metadata_path,source,expected_sha,step,data_path=sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint']==source
assert metadata['data_path']==data_path
assert metadata['optimizer']=='adamw'
assert int(metadata['steps'])==int(step)
assert float(metadata['learning_rate'])==1e-6
assert metadata['lightning_decoupled_rewards'] is True
assert float(metadata['lightning_nll_coef'])==0.1
assert metadata['lightning_reward_channels']==['exact','dense_shape_cell_invalid']
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(8<<20),b''): h.update(block)
assert h.hexdigest()==expected_sha
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==int(step)
assert int(payload['total_steps'])==int(step)
assert 'model_state_dict' in payload
PY_VALIDATE_RL
}

train_arm() {
  local arm="$1" source="$2" source_config="$3" source_sha="$4"
  local out="$RUN_ROOT/arms/$arm"
  if validate_rl_checkpoint "$arm" "$source" "$source_sha" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete LightningRL arm=$arm"
    return
  fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete LightningRL arm: $out" >&2
    exit 1
  }
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_DIR="$RUN_ROOT/wandb" WANDB_MODE=online \
    "$PY" -u train_drm_rl.py \
      --source-config "$source_config" --load-checkpoint "$source" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEP" --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --local-advantage-coef 1.0 --generalization-advantage-coef 1.0 \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --lightning-decoupled-rewards --lightning-nll-coef 0.1 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1.0 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval "$RL_STEP" \
      --checkpoint-keep 1 --max-grad-norm 1.0 --seed "$RL_SEED" \
      --wandb-project ARC-2026-DRM-RL --wandb-mode online --disable-compile
  validate_rl_checkpoint "$arm" "$source" "$source_sha"
}

metrics_valid() {
  local metrics="$1" checkpoint="$2"
  test -s "$metrics" || return 1
  "$PY" - "$metrics" "$checkpoint" "$RL_STEP" <<'PY_VALIDATE_METRICS'
import json,math,sys
p=json.load(open(sys.argv[1])); assert p['checkpoint']==sys.argv[2]
assert int(p['step'])==int(sys.argv[3]); m=p['metrics']
for group in ('arc15_hard100','arc2_full120'):
    for k in (1,2,5,10,32):
        assert math.isfinite(float(m[f'ARC/{group}/pass@{k}']))
assert math.isfinite(float(m['all']['accuracy']))
PY_VALIDATE_METRICS
}

evaluate_arm() {
  local arm="$1" checkpoint="$2" config="$3"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$RL_STEP/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete LightningRL eval=$arm"
    return
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$config" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEP" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$EVAL_DATA]" \
      "data_paths_test=[$EVAL_DATA]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  metrics_valid "$metrics" "$checkpoint"
}

train_arm matched_control "$CONTROL_SOURCE" "$CONTROL_SOURCE_CONFIG" \
  "$CONTROL_SOURCE_SHA"
train_arm input_denoising_lite_annealed_aux "$CONJOINT_SOURCE" \
  "$CONJOINT_SOURCE_CONFIG" "$CONJOINT_SOURCE_SHA"

evaluate_arm matched_control "$RUN_ROOT/arms/matched_control/step_$RL_STEP" \
  "$CONTROL_CONFIG"
evaluate_arm input_denoising_lite_annealed_aux \
  "$RUN_ROOT/arms/input_denoising_lite_annealed_aux/step_$RL_STEP" \
  "$CONJOINT_CONFIG"

CONTROL_NO_RL="$CONJOINT_RUN/evals/post_ttt/matched_control/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_NO_RL="$CONJOINT_RUN/evals/post_ttt/input_denoising_lite_annealed_aux/airv32/step_6250/evaluators/ARC/candidate_diagnostics.json"
CONTROL_CONVENTIONAL="$FACTORIAL_RUN/evals/matched_control/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_CONVENTIONAL="$FACTORIAL_RUN/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
CONTROL_LIGHTNING="$RUN_ROOT/evals/matched_control/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
CONJOINT_LIGHTNING="$RUN_ROOT/evals/input_denoising_lite_annealed_aux/airv32/step_$RL_STEP/evaluators/ARC/candidate_diagnostics.json"
for path in "$CONTROL_NO_RL" "$CONJOINT_NO_RL" \
  "$CONTROL_CONVENTIONAL" "$CONJOINT_CONVENTIONAL" \
  "$CONTROL_LIGHTNING" "$CONJOINT_LIGHTNING"; do
  test -s "$path" || { echo "missing LightningRL diagnostics: $path" >&2; exit 1; }
done

"$PY" scripts/analyze_conjoint_rl_interaction.py \
  --control-no-rl "$CONTROL_NO_RL" --control-rl "$CONTROL_LIGHTNING" \
  --conjoint-no-rl "$CONJOINT_NO_RL" --conjoint-rl "$CONJOINT_LIGHTNING" \
  --output "$RUN_ROOT/lightning_vs_no_rl.json" --bootstrap-resamples 10000

"$PY" scripts/analyze_conjoint_rl_interaction.py \
  --control-no-rl "$CONTROL_CONVENTIONAL" --control-rl "$CONTROL_LIGHTNING" \
  --conjoint-no-rl "$CONJOINT_CONVENTIONAL" --conjoint-rl "$CONJOINT_LIGHTNING" \
  --output "$RUN_ROOT/lightning_vs_conventional_rl.json" \
  --bootstrap-resamples 10000

touch "$RUN_ROOT/LIGHTNING_DECOUPLED_RL_COMPLETE"
echo "[$(date -Is)] LightningRL-inspired comparison complete: $RUN_ROOT"
