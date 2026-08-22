#!/usr/bin/env bash
set -euo pipefail

# Direct Pass@2 policy optimization (PKPO, arXiv:2505.15201), serialized
# after SPG. The scalar arm is a fully matched control; a conditional second
# phase tests Pass@2 exploration followed by ordinary reward consolidation.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_pkpo_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_spg_rl_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_pkpo_rl_20260810}"
SOURCE_CONFIG="$UPSTREAM/selected/selected_ttt10000/checkpoints/all_config.yaml"
SOURCE_CHECKPOINT="$UPSTREAM/selected/selected_ttt10000/checkpoints/step_5000"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS=100
CONSOLIDATION_STEPS=100
PROMPT_BATCH=4
GROUP_SIZE=8
AUGMENTATION_VIEWS=2
TARGET_K=2
RL_LR=1e-5
RL_SEED=825201
EVAL_SEED=20260808
EVAL_BATCH=192
MILESTONES=(50 100)
ARMS=(scalar hybrid exact)

declare -A EXACT_COEF=([scalar]=0 [hybrid]=0.5 [exact]=1)

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/SPG_RL_COMPLETE"; do
  echo "[$(date -Is)] waiting for SPG predecessor"
  sleep 60
done

for path in "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$TRAIN_DATA/train/dataset.json" "$SUITES/aug32/eval_suite_manifest.json" \
  "$SUITES/aug128/eval_suite_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done

if ! test -f "$RUN_ROOT/PKPO_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'pass_at or pkpo'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_pkpo_rl.sh
  touch "$RUN_ROOT/PKPO_PREFLIGHT_COMPLETE"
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
paper=https://arxiv.org/abs/2505.15201
analysis=https://arxiv.org/abs/2510.23049
tradeoff_warning=https://arxiv.org/abs/2602.21189
protocol=direct asymmetric binary exact-grid Pass@2 GRPO_K
exact_reward_mode=decoded
exact_reward_semantics=evaluator maximum-color rectangle at the augmented output origin
source_checkpoint=$SOURCE_CHECKPOINT
source_sha256=$SOURCE_SHA
source_pretraining_step=1600000
source_ttt_step=5000
training_split=support-derived train only
query_split=held-out evaluation only
arms=${ARMS[*]}
exact_advantage_coefficients=0 0.5 1
pass_at_k=$TARGET_K
group_size=$GROUP_SIZE
prompt_batch=$PROMPT_BATCH
augmentation_views=$AUGMENTATION_VIEWS
rollout_rows_per_update=$((PROMPT_BATCH * GROUP_SIZE * AUGMENTATION_VIEWS))
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_optimizer=adam_atan2
sft_coefficient=0.25 matched support anchor
selection=random AIRV32 pass@2 then pass@1 pass@5 pass@10 cell
conditional_followup=winner non-scalar and pass@2 strictly exceeds scalar; 100 scalar consolidation updates
consolidation_promotion=retain pass@2 gain without degrading pass@1
confirmation=random and confidence AIRV128 for promoted checkpoint
eval_seed=$EVAL_SEED
EOF

validate_checkpoint() {
  local run_dir="$1" checkpoint="$2" step="$3" total="$4" source="$5" coef="$6"
  test -s "$checkpoint" && test -s "$run_dir/training_metrics.jsonl" || return 1
  "$PY" - "$checkpoint" "$run_dir/rl_run.json" "$source" "$step" "$total" \
    "$coef" "$TARGET_K" "$GROUP_SIZE" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,coef,target_k,group_size=sys.argv[1:]
m=json.load(open(metadata_path))
assert m['load_checkpoint']==source
assert m['token_objective']=='reinforce' and int(m['policy_epochs'])==1
assert m['exact_reward_mode']=='decoded'
assert m['exact_reward_semantics']==('evaluator_maximum_color_rectangle_'
                                     'at_augmented_output_origin')
assert int(m['pass_at_k'])==int(target_k)
assert float(m['pass_at_k_exact_coef'])==float(coef)
assert m['pass_at_k_estimator']=='direct_asymmetric_grpo_k_leave_one_out'
assert int(m['group_size'])==int(group_size)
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
  local label="$1" remasking="$2" views="$3" checkpoint="$4" step="$5"
  local confidence=false; test "$remasking" = confidence && confidence=true
  local out="$RUN_ROOT/evals/$label/$remasking/airv$views"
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

train_stage() {
  local label="$1" run_dir="$2" source_config="$3" source_checkpoint="$4"
  local steps="$5" coef="$6" prompt_batch="$7" group_size="$8" seed="$9"
  if validate_checkpoint "$run_dir" "$run_dir/step_$steps" "$steps" "$steps" \
      "$source_checkpoint" "$coef" 2>/dev/null; then return; fi
  if test -e "$run_dir/rl_run.json"; then
    echo "incomplete PKPO stage exists; refusing overwrite: $run_dir" >&2; exit 1
  fi
  mkdir -p "$run_dir"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$source_config" --load-checkpoint "$source_checkpoint" \
      --data-path "$TRAIN_DATA" --output-dir "$run_dir" \
      --run-name "drm_w2048_ttt5k_pkpo_${label}_seed${seed}" \
      --steps "$steps" --prompt-batch-size "$prompt_batch" \
      --group-size "$group_size" --augmentation-views "$AUGMENTATION_VIEWS" \
      --augmentation-view-mode full --token-objective reinforce \
      --exact-reward-mode decoded \
      --pass-at-k "$TARGET_K" --pass-at-k-exact-coef "$coef" \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
      --checkpoint-interval 50 --checkpoint-keep 2 --max-grad-norm 1.0 \
      --seed "$seed" --disable-compile --wandb-project ARC-2026-DRM-RL
}

if ! test -f "$RUN_ROOT/PKPO_CUDA_SMOKE_COMPLETE"; then
  smoke="$RUN_ROOT/smoke_hybrid"
  if test -e "$smoke/rl_run.json" && ! test -s "$smoke/step_1"; then
    echo "incomplete PKPO smoke exists; refusing overwrite" >&2; exit 1
  fi
  if ! test -s "$smoke/step_1"; then
    env DISABLE_COMPILE=1 WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$smoke" \
      --run-name pkpo_width2048_smoke --steps 1 --prompt-batch-size 2 \
      --group-size 4 --augmentation-views 1 --token-objective reinforce \
      --exact-reward-mode decoded \
      --pass-at-k 2 --pass-at-k-exact-coef 0.5 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0.25 \
      --position-coef 0 --entropy-coef 0 --gradient-boundaries 1 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1.0 \
      --seed "$RL_SEED" --disable-compile --wandb-mode disabled
  fi
  "$PY" - "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==1 and rows[0]['step']==1
for key in ('rl/pkpo_pass_at_k_estimate','rl/pkpo_fail_weight','rl/pkpo_advantage_abs'):
    assert key in rows[0]
PY_SMOKE
  touch "$RUN_ROOT/PKPO_CUDA_SMOKE_COMPLETE"
fi

for arm in "${ARMS[@]}"; do
  train_stage "$arm" "$RUN_ROOT/$arm" "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
    "$RL_STEPS" "${EXACT_COEF[$arm]}" "$PROMPT_BATCH" "$GROUP_SIZE" "$RL_SEED"
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$RUN_ROOT/$arm" "$RUN_ROOT/$arm/step_$step" "$step" \
      "$RL_STEPS" "$SOURCE_CHECKPOINT" "${EXACT_COEF[$arm]}"
    evaluate_one "$arm" random 32 "$RUN_ROOT/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm in ('scalar','hybrid','exact'):
    for p in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(p.read_text()); m=x['metrics']; step=int(p.parent.name.split('_')[-1])
        rows.append({'arm':arm,'rl_step':step,'checkpoint':x['checkpoint'],
            **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
            'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')})
key=lambda r:(r['pass@2'],r['pass@1'],r['pass@5'],r['pass@10'],r['cell_accuracy'])
winner=max(rows,key=key); scalar=max((r for r in rows if r['arm']=='scalar'),key=key)
gate=winner['arm']!='scalar' and winner['pass@2']>scalar['pass@2']
summary={'protocol':'direct exact-grid Pass@2 GRPO_K screen','rows':rows,'winner':winner,
 'scalar_control':scalar,'consolidation_gate_passed':gate}
(root/'random_airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(winner,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SELECT

GATE="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["consolidation_gate_passed"]))' "$RUN_ROOT/random_airv32_summary.json")"
WINNER_ARM="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/winner.json")"
WINNER_STEP="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["rl_step"])' "$RUN_ROOT/winner.json")"
WINNER_CHECKPOINT="$RUN_ROOT/$WINNER_ARM/step_$WINNER_STEP"
PROMOTED_LABEL="$WINNER_ARM"
PROMOTED_STEP="$WINNER_STEP"
PROMOTED_CHECKPOINT="$WINNER_CHECKPOINT"

if test "$GATE" -eq 1; then
  CONSOLIDATION_LABEL="${WINNER_ARM}_then_scalar"
  CONSOLIDATION_RUN="$RUN_ROOT/$CONSOLIDATION_LABEL"
  train_stage "$CONSOLIDATION_LABEL" "$CONSOLIDATION_RUN" \
    "$RUN_ROOT/$WINNER_ARM/all_config.yaml" "$WINNER_CHECKPOINT" \
    "$CONSOLIDATION_STEPS" 0 "$PROMPT_BATCH" "$GROUP_SIZE" "$((RL_SEED + 1))"
  evaluate_one "$CONSOLIDATION_LABEL" random 32 \
    "$CONSOLIDATION_RUN/step_$CONSOLIDATION_STEPS" "$CONSOLIDATION_STEPS"
  "$PY" - "$RUN_ROOT" "$CONSOLIDATION_LABEL" <<'PY_PROMOTE'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); label=sys.argv[2]
base=json.loads((root/'winner.json').read_text())
x=json.loads((root/f'evals/{label}/random/airv32/step_100/metrics.json').read_text()); m=x['metrics']
row={'arm':label,'rl_step':200,'stage_step':100,'checkpoint':x['checkpoint'],
 **{f'pass@{k}':m[f'ARC/arc2_holdout30/pass@{k}'] for k in (1,2,5,10,32)},
 'cell_accuracy':m['all']['accuracy'],'shape_accuracy':m['all'].get('shape_accuracy')}
promote=row['pass@2']>=base['pass@2'] and row['pass@1']>=base['pass@1']
out={'pre_consolidation':base,'consolidation':row,'promotion_gate_passed':promote,
 'promoted':row if promote else base}
(root/'consolidation_summary.json').write_text(json.dumps(out,indent=2)+'\n')
(root/'promoted.json').write_text(json.dumps(out['promoted'],indent=2)+'\n')
print(json.dumps(out,indent=2))
PY_PROMOTE
  PROMOTED_LABEL="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$RUN_ROOT/promoted.json")"
  PROMOTED_STEP="$($PY -c 'import json,sys; x=json.load(open(sys.argv[1])); print(x.get("stage_step",x["rl_step"]))' "$RUN_ROOT/promoted.json")"
  PROMOTED_CHECKPOINT="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$RUN_ROOT/promoted.json")"
else
  touch "$RUN_ROOT/PKPO_CONSOLIDATION_SKIPPED"
fi

evaluate_one "$PROMOTED_LABEL" random 128 "$PROMOTED_CHECKPOINT" "$PROMOTED_STEP"
evaluate_one "$PROMOTED_LABEL" confidence 32 "$PROMOTED_CHECKPOINT" "$PROMOTED_STEP"
evaluate_one "$PROMOTED_LABEL" confidence 128 "$PROMOTED_CHECKPOINT" "$PROMOTED_STEP"

touch "$RUN_ROOT/PKPO_RL_COMPLETE"
echo "[$(date -Is)] PKPO complete promoted=$PROMOTED_LABEL"
