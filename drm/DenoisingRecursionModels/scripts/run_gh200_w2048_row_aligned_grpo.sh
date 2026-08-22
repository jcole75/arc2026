#!/usr/bin/env bash
set -euo pipefail

# Coverage-first ARC row-credit pilot. This is deliberately isolated in its
# own checkout and waits for the prespecified post-conjoint RL queue before
# consuming the GPU.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_row_aligned_grpo_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
QUEUE_SUMMARY="${DRM_QUEUE_SUMMARY:-$BASE/runs/drm_w2048_step1600k_ttt5k_rl_queue_summary_20260809}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809}"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-200}"
PROMPT_BATCH="${DRM_RL_PROMPT_BATCH:-8}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
AUGMENTATION_VIEWS="${DRM_RL_AUGMENTATION_VIEWS:-2}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-820081}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
CHECKPOINT_INTERVAL=25
MILESTONES=(25 50 75 100 125 150 175 200)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$QUEUE_SUMMARY/RL_QUEUE_SUMMARY_COMPLETE"; do
  echo "[$(date -Is)] waiting for prespecified post-conjoint RL queue summary"
  sleep 60
done

if ! test -f "$RUN_ROOT/ROW_ALIGNED_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl_views.py \
    tests/test_select_coverage_first_source.py \
    -k 'row_exact or row_aligned or coverage or selector'
  "$PY" -m py_compile models/drm_rl.py puzzle_dataset.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_row_aligned_grpo.sh
  touch "$RUN_ROOT/ROW_ALIGNED_PREFLIGHT_COMPLETE"
fi

# This is an explicitly label-informed diagnostic source selection requested to
# test whether RL can promote already-covered correct answers. It is not a
# deployable checkpoint-selection rule. Every candidate below was evaluated
# under the same fixed AIRV-128 suite/seed; the selector maximizes pass@max,
# then minimizes covered-answer rank, then maximizes pass@2.
if ! test -f "$RUN_ROOT/source_selection.json"; then
  "$PY" scripts/select_coverage_first_source.py \
    --task-group arc2_holdout30 --max-k 128 \
    --output "$RUN_ROOT/source_selection.json" \
    --metrics "$UPSTREAM/selected/evals/selected_ttt5000/airv128/step_5000/metrics.json" \
    --metrics "$UPSTREAM/selected/evals/selected_ttt10000/airv128/step_5000/metrics.json" \
    --metrics "$UPSTREAM/selected/evals/selected_ttt10000/airv128/step_10000/metrics.json" \
    --metrics "$UPSTREAM/selected/evals/selected_ttt25000/airv128/step_25000/metrics.json"
fi

eval "$("$PY" - "$RUN_ROOT/source_selection.json" <<'PY_SOURCE_ENV'
import json, shlex, sys
selection=json.load(open(sys.argv[1])); winner=selection['winner']
assert selection['selection_uses_query_labels'] is True
assert selection['deployable_selection'] is False
checkpoint=winner['checkpoint']
print('SOURCE_CHECKPOINT='+shlex.quote(checkpoint))
print('SOURCE_CONFIG='+shlex.quote(str(__import__('pathlib').Path(checkpoint).parent/'all_config.yaml')))
print('SOURCE_STEP='+shlex.quote(str(winner['step'])))
PY_SOURCE_ENV
)"
test -s "$SOURCE_CHECKPOINT"
test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib, sys
h=hashlib.sha256()
with open(sys.argv[1], 'rb') as stream:
    for chunk in iter(lambda: stream.read(16 << 20), b''):
        h.update(chunk)
print(h.hexdigest())
PY_SHA
)"
cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
repo_root=$ROOT
train_drm_rl_sha256=$(sha256sum "$ROOT/train_drm_rl.py" | awk '{print $1}')
drm_rl_sha256=$(sha256sum "$ROOT/models/drm_rl.py" | awk '{print $1}')
puzzle_dataset_sha256=$(sha256sum "$ROOT/puzzle_dataset.py" | awk '{print $1}')
protocol=coverage-first source -> matched full-view scalar, row-aligned scalar, and row-aligned exact-row GRPO
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_ttt_step=$SOURCE_STEP
source_selection=$RUN_ROOT/source_selection.json
source_selection_uses_query_labels=true
source_selection_deployable=false
training_split=support-derived train only
query_split=held-out evaluation only
training_data=$TRAIN_DATA
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
rl_seed=$RL_SEED
selection=AIRV32 pass@max then pass@2 pass@1 pass@5 pass@10 cell
eval_seed=$EVAL_SEED
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then
  echo "[$(date -Is)] row-aligned GRPO preflight and source selection complete"
  exit 0
fi

validate_rl_checkpoint() {
  local arm="$1" step="$2" mode="$3" row_coef="$4" generalization_coef="$5"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" "$mode" "$row_coef" "$generalization_coef" <<'PY_VALIDATE_RL'
import json, sys, torch
checkpoint, metadata_path, source, step, total_steps, mode, row_coef, gen_coef=sys.argv[1:]
metadata=json.load(open(metadata_path))
assert metadata['load_checkpoint']==source
assert metadata['augmentation_view_mode']==mode
assert float(metadata['row_exact_coef'])==float(row_coef)
assert float(metadata['generalization_advantage_coef'])==float(gen_coef)
payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(payload['step'])==int(step)
assert int(payload['total_steps'])==int(total_steps)
assert 'model_state_dict' in payload
PY_VALIDATE_RL
}

train_arm() {
  local arm="$1" mode="$2" row_coef="$3" generalization_coef="$4"
  local out="$RUN_ROOT/arms/$arm"
  if validate_rl_checkpoint "$arm" "$RL_STEPS" "$mode" "$row_coef" "$generalization_coef" 2>/dev/null; then
    echo "[$(date -Is)] reusing complete arm=$arm"
    return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete arm exists at $out; refusing to overwrite" >&2
    exit 1
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode "$mode" --local-advantage-coef 1.0 \
      --generalization-advantage-coef "$generalization_coef" \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --row-exact-coef "$row_coef" --optimizer adam_atan2 \
      --learning-rate "$RL_LR" --sft-coef 0.25 --position-coef 1.0 \
      --entropy-coef 1e-3 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval "$CHECKPOINT_INTERVAL" --checkpoint-keep 8 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  for step in "${MILESTONES[@]}"; do
    validate_rl_checkpoint "$arm" "$step" "$mode" "$row_coef" "$generalization_coef"
  done
}

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3" views="$4"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" "$views" <<'PY_VALIDATE_METRICS'
import json, math, sys
payload=json.load(open(sys.argv[1])); assert payload['checkpoint']==sys.argv[2]
assert int(payload['step'])==int(sys.argv[3]); views=int(sys.argv[4])
metrics=payload['metrics']; group='ARC/arc2_holdout30'
for k in (1,2,5,10,views):
    assert math.isfinite(float(metrics[f'{group}/pass@{k}']))
assert math.isfinite(float(metrics['all']['accuracy']))
PY_VALIDATE_METRICS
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

train_arm full_view_scalar full 0.0 1.0
train_arm row_aligned_scalar row_aligned 0.0 0.0
train_arm row_aligned_exact05 row_aligned 0.5 0.0

for arm in full_view_scalar row_aligned_scalar row_aligned_exact05; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" "$RUN_ROOT/arms/$arm/step_$step" "$step" 32
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" <<'PY_SUMMARY'
import json, sys
from pathlib import Path

root,prior=map(Path,sys.argv[1:]); rows=[]
for label in ('control','full_view_scalar','row_aligned_scalar','row_aligned_exact05'):
    for path in sorted((root/f'evals/random_{label}/airv32').glob('step_*/metrics.json')):
        payload=json.loads(path.read_text()); metrics=payload['metrics']
        step=int(path.parent.name.removeprefix('step_')); group='ARC/arc2_holdout30'
        rows.append({
            'arm':label,'rl_step':0 if label=='control' else step,
            'checkpoint':payload['checkpoint'],
            **{f'pass@{k}':float(metrics[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
            'cell_accuracy':float(metrics['all']['accuracy']),
            'shape_accuracy':metrics['all'].get('shape_accuracy'),
        })
def key(row):
    return tuple(row[f'pass@{k}'] for k in (32,2,1,5,10))+(row['cell_accuracy'],)
arm_winners={arm:max((row for row in rows if row['arm']==arm),key=key)
             for arm in ('full_view_scalar','row_aligned_scalar','row_aligned_exact05')}
winner=max(arm_winners.values(),key=key)
summary={
    'selection':'preserve AIRV32 pass@max, then pass@2/pass@1/pass@5/pass@10/cell',
    'source_selection':json.loads((root/'source_selection.json').read_text()),
    'rows':rows,'arm_winners':arm_winners,'winner':winner,
    'historical_generalized':json.loads((prior/'winner.json').read_text()),
}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

evaluate_one control "$SOURCE_CHECKPOINT" "$SOURCE_STEP" 128
for arm in full_view_scalar row_aligned_scalar row_aligned_exact05; do
  eval "$("$PY" - "$RUN_ROOT/airv32_summary.json" "$arm" <<'PY_ARM_WINNER'
import json, shlex, sys
row=json.load(open(sys.argv[1]))['arm_winners'][sys.argv[2]]
print('ARM_STEP='+shlex.quote(str(row['rl_step'])))
print('ARM_CHECKPOINT='+shlex.quote(row['checkpoint']))
PY_ARM_WINNER
)"
  evaluate_one "$arm" "$ARM_CHECKPOINT" "$ARM_STEP" 128
  for views in 32 128; do
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$RUN_ROOT/evals/random_control/airv$views/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$RUN_ROOT/evals/random_$arm/airv$views/step_$ARM_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --output "$RUN_ROOT/diagnostics/control_vs_${arm}_airv${views}.json"
  done
done

touch "$RUN_ROOT/ROW_ALIGNED_GRPO_COMPLETE"
echo "[$(date -Is)] row-aligned GRPO pilot complete"
