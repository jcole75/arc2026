#!/usr/bin/env bash
set -euo pipefail

# Categorical adaptation of GROW (arXiv:2608.03215): signed group-relative
# advantages weight forward-masked completion NLL, stabilized by a frozen-
# source same-state KL. This is not the paper's continuous W2 objective.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_grow_rl_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PRIOR_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808"
DGA_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_dga_rl_20260809"
LIFT_RUN="$BASE/runs/drm_w2048_step1600k_lift_inspired_ttt_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_grow_rl_20260809}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=200
PROMPT_BATCH=8
GROUP_SIZE=4
AUGMENTATION_VIEWS=2
RL_LR=1e-6
RL_SEED=820081
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(25 50 100 200)
ARMS=(kl001 kl0025 kl01)

declare -A KL_COEFFICIENT=(
  [kl001]=0.01
  [kl0025]=0.025
  [kl01]=0.1
)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$LIFT_RUN/LIFT_INSPIRED_TTT_COMPLETE"; do
  echo "[$(date -Is)] waiting for completed post-conjoint queue and LIFT screen"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json" "$PRIOR_RUN/winner.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/GROW_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py -k grow
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_grow_rl.sh
  touch "$RUN_ROOT/GROW_PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$($PY - "$SOURCE_CHECKPOINT" <<'PY_SHA'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as stream:
    for chunk in iter(lambda:stream.read(16<<20),b''): h.update(chunk)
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
protocol=categorical GROW signed advantage-weighted forward denoising
paper=https://arxiv.org/abs/2608.03215
adaptation=categorical same-state KL replaces continuous W2 velocity anchor
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=kl001 kl0025 kl01
grow_reference_kl_coefficients=0.01 0.025 0.1
grow_weight=signed group-normalized advantage
grow_uniform_mask_samples=3
grow_reference=frozen exact source model for complete run
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
rl_prompt_batch=$PROMPT_BATCH
rl_group_size=$GROUP_SIZE
rl_augmentation_views=$AUGMENTATION_VIEWS
rl_logical_rollouts=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
sft_coefficient=0.25 matched legacy support anchor
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell across arm and horizon
confirmation=random and confidence AIRV32/128 for selected checkpoint
eval_seed=$EVAL_SEED
EOF

validate_checkpoint() {
  local arm="$1" checkpoint="$2" step="$3"
  test -s "$checkpoint" && test -s "$RUN_ROOT/$arm/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/$arm/rl_run.json" "$SOURCE_CHECKPOINT" \
    "$step" "$RL_STEPS" "${KL_COEFFICIENT[$arm]}" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,coefficient=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['algorithm']=='signed advantage-weighted categorical denoising with frozen-reference KL'
assert m['token_objective']=='grow' and int(m['policy_epochs'])==1
assert int(m['grow_mask_samples'])==3 and m['grow_timestep_region']=='uniform'
assert m['grow_reference']=='frozen_exact_source_model'
assert m['grow_reference_update']=='none_frozen_for_complete_run'
assert float(m['grow_reference_kl_coef'])==float(coefficient)
assert float(m['position_coef'])==0 and float(m['entropy_coef'])==0
x=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert int(x['step'])==int(step) and int(x['total_steps'])==int(total)
PY_VALIDATE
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
  local arm="$1" remasking="$2" views="$3" checkpoint="$4" step="$5"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$arm/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

if ! test -f "$RUN_ROOT/GROW_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke_kl0025"
  if test -e "$smoke/rl_run.json" && ! test -s "$smoke/step_1"; then
    echo "incomplete GROW smoke exists; refusing overwrite: $smoke" >&2
    exit 1
  fi
  if ! test -s "$smoke/step_1"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name grow_categorical_width2048_smoke --steps 1 \
      --prompt-batch-size 2 --group-size 2 --augmentation-views 1 \
      --token-objective grow --grow-reference-kl-coef 0.025 \
      --grow-mask-samples 3 --optimizer adam_atan2 --learning-rate "$RL_LR" \
      --sft-coef 0.25 --position-coef 0 --entropy-coef 0 \
      --gradient-boundaries 1 --checkpoint-interval 1 --checkpoint-keep 1 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
for key in ('grow_loss','grow_signed_diffusion_loss','grow_reference_kl','grow_active_fraction'):
    assert key in rows[0]
PY_SMOKE
  touch "$RUN_ROOT/GROW_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  mkdir -p "$RUN_ROOT/$arm"
  if ! validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$RL_STEPS" "$RL_STEPS" 2>/dev/null; then
    if test -e "$RUN_ROOT/$arm/rl_run.json"; then
      echo "incomplete GROW arm exists; refusing overwrite: $arm" >&2
      exit 1
    fi
    env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
        --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/$arm" \
        --run-name "drm_w2048_ttt5k_grow_${arm}_g4_v2_b8_s200_seed820081" \
        --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
        --group-size "$GROUP_SIZE" --augmentation-views "$AUGMENTATION_VIEWS" \
        --augmentation-view-mode full --token-objective grow \
        --grow-reference-kl-coef "${KL_COEFFICIENT[$arm]}" \
        --grow-mask-samples 3 --optimizer adam_atan2 --learning-rate "$RL_LR" \
        --sft-coef 0.25 --position-coef 0 --entropy-coef 0 \
        --gradient-boundaries 1 --checkpoint-interval 25 --checkpoint-keep 8 \
        --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
        --wandb-project ARC-2026-DRM-RL
  fi
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$RUN_ROOT/$arm/step_$step" "$step"
    evaluate_one "$arm" random 32 "$RUN_ROOT/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" "$PRIOR_RUN" "$DGA_RUN" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,prior,dga=map(Path,sys.argv[1:]); rows=[]
for arm in ('kl001','kl0025','kl01'):
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key)
summary={'protocol':'categorical GROW signed group-relative denoising with frozen-reference same-state KL',
 'adaptation_warning':'categorical DRM adaptation; reference KL is not the paper continuous W2 velocity penalty',
 'selection':'random AIRV32; pass@2, pass@1, pass@5, pass@10, cell across arm and horizon',
 'rows':rows,'winner':winner,
 'baselines':{'control':json.loads((prior/'airv32_summary.json').read_text())['control'],
              'generalized_reinforce':json.loads((prior/'winner.json').read_text())}}
if (dga/'summary.json').is_file(): summary['baselines']['dga']=json.loads((dga/'summary.json').read_text())
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/$WINNER_ARM/step_$WINNER_STEP"
evaluate_one "$WINNER_ARM" random 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 32 "$WINNER_CHECKPOINT" "$WINNER_STEP"
evaluate_one "$WINNER_ARM" confidence 128 "$WINNER_CHECKPOINT" "$WINNER_STEP"

for remasking in random confidence; do
  for views in 32 128; do
    test "$remasking" = random && test "$views" -eq 32 && continue
    control="$PRIOR_RUN/evals/${remasking}_control/airv$views/step_5000/evaluators/ARC/candidate_diagnostics.json"
    treatment="$RUN_ROOT/evals/$WINNER_ARM/$remasking/airv$views/step_$WINNER_STEP/evaluators/ARC/candidate_diagnostics.json"
    if test -s "$control"; then
      "$PY" scripts/compare_arc_candidate_ranks.py --control "$control" \
        --treatment "$treatment" \
        --output "$RUN_ROOT/control_vs_winner_${remasking}_airv$views.json"
    fi
  done
done

touch "$RUN_ROOT/GROW_RL_COMPLETE"
echo "[$(date -Is)] categorical GROW complete winner=$WINNER_ARM step=$WINNER_STEP"
