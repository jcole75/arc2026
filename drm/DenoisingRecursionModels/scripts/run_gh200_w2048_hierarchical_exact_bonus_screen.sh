#!/usr/bin/env bash
set -euo pipefail

# Causal reward-composition screen motivated by the matched geometry result:
# keep content-match credit and add a smaller evaluator-decoded exact bonus.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_source_high_oracle_papo_factorial_rl_20260810/PAPO_FACTORIAL_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_hierarchical_exact_bonus_screen_20260811}"
CONJOINT="$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808"
SOURCE_DIR="$CONJOINT/ttt/input_denoising_lite_annealed_aux"
SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
SOURCE="$SOURCE_DIR/step_6250"
SOURCE_SHA=9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9
FRESH="$BASE/runs/drm_w2048_decoded_geometry_content_control_20260811"
DECODED="$BASE/runs/drm_w2048_decoded_exact_grpo_replication_20260811"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL_DATA="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL_CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
TRAIN_SEED=820102
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
STEPS=125
MILESTONES=(25 125)
ARMS=(bonus025 bonus050 bonus100)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/analysis" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another hierarchical reward launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for serialized predecessor: $WAIT_MARKER"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] predecessor complete; waiting for CUDA context exit"
  sleep 10
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$PY" "$SOURCE_CONFIG" "$SOURCE" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL_DATA/eval_suite_manifest.json" \
  "$FRESH/summary.json" "$DECODED/summary.json"; do
  test -s "$path" || { echo "missing hierarchical reward input: $path" >&2; exit 1; }
done
test "$(sha256sum "$SOURCE" | awk '{print $1}')" = "$SOURCE_SHA"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_hierarchical_exact_bonus_launcher.py \
    tests/test_drm_rl.py -k 'hierarchical or arc_decoded_exact or exact_bonus'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_hierarchical_exact_bonus_screen.sh
  "$PY" - "$TRAIN_DATA/eval_suite_manifest.json" \
    "$EVAL_DATA/eval_suite_manifest.json" <<'PY_DATA'
import json,sys
train,evaluation=(json.load(open(path)) for path in sys.argv[1:])
assert train['num_aug']==0 and evaluation['num_aug']==32
expected={'arc15_hard100':{'tasks':100,'support_pairs':400,'query_outputs':100},
          'arc2_full120':{'tasks':120,'support_pairs':358,'query_outputs':172}}
assert train['task_groups']==expected and evaluation['task_groups']==expected
PY_DATA
  if ! test -f "$RUN_ROOT/CUDA_SMOKE_COMPLETE"; then
    smoke="$RUN_ROOT/cuda_smoke"
    test ! -e "$smoke/rl_run.json" || {
      echo "refusing to overwrite incomplete hierarchical CUDA smoke" >&2; exit 1;
    }
    env DISABLE_COMPILE=1 WANDB_MODE=disabled \
      "$PY" -u train_drm_rl.py \
        --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
        --data-path "$TRAIN_DATA" --output-dir "$smoke" \
        --steps 1 --policy-epochs 1 --prompt-batch-size 2 --group-size 2 \
        --augmentation-views 2 --augmentation-view-mode full \
        --generalization-minimum-weight 0.5 \
        --generalization-consistency-weight 0.25 \
        --generalization-advantage-coef 1 --local-advantage-coef 1 \
        --exact-reward-mode content_only --decoded-exact-bonus-weight 0.5 \
        --token-objective reinforce --optimizer adamw --learning-rate 1e-6 \
        --sft-coef 0.25 --position-coef 1 --entropy-coef 0.001 \
        --token-temperature 0.9 --position-temperature 0.5 \
        --gradient-boundaries 2 --checkpoint-interval 1 --checkpoint-keep 1 \
        --max-grad-norm 1 --seed "$TRAIN_SEED" --wandb-mode disabled \
        --disable-compile
    "$PY" - "$smoke/rl_run.json" "$smoke/training_metrics.jsonl" <<'PY_SMOKE'
import json,math,sys
metadata=json.load(open(sys.argv[1]))
rows=[json.loads(line) for line in open(sys.argv[2]) if line.strip()]
assert metadata['exact_reward_mode']=='content_only'
assert float(metadata['decoded_exact_bonus_weight'])==0.5
assert len(rows)==1 and rows[0]['step']==1
row=rows[0]
assert math.isfinite(float(row['train/grad_norm']))
assert float(row['train/steps_per_second'])>0
assert abs(float(row['rl/decoded_exact_bonus'])-
           0.5*float(row['rl/decoded_exact']))<1e-7
PY_SMOKE
    touch "$RUN_ROOT/CUDA_SMOKE_COMPLETE"
  fi
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
source_checkpoint=$SOURCE
source_checkpoint_sha256=$SOURCE_SHA
causal_change=content-only reward plus evaluator-decoded exact completion bonus
bonus_weights=0.25,0.5,1.0
steps=125
milestones=25,125
training=AdamW 1e-6, batch 8, group 4, two dynamic complete online views
evaluation=full ARC-1.5 hard100 plus ARC-2 full120, AIRV32, random remasking
selection=none; report all arms and both milestones
EOF

bonus_for() {
  case "$1" in
    bonus025) echo 0.25 ;;
    bonus050) echo 0.5 ;;
    bonus100) echo 1.0 ;;
    *) return 1 ;;
  esac
}

validate_checkpoint() {
  local arm="$1" step="$2" bonus="$3"
  local out="$RUN_ROOT/arms/$arm"
  local checkpoint="$out/step_$step"
  test -s "$checkpoint" && test -s "$out/rl_run.json" || return 1
  "$PY" - "$out/rl_run.json" "$SOURCE" "$step" "$bonus" <<'PY_CHECKPOINT'
import json,sys
m=json.load(open(sys.argv[1])); source=sys.argv[2]
step=int(sys.argv[3]); bonus=float(sys.argv[4])
assert m['load_checkpoint']==source and m['exact_reward_mode']=='content_only'
assert float(m['decoded_exact_bonus_weight'])==bonus
assert m['optimizer']=='adamw' and float(m['learning_rate'])==1e-6
assert int(m['steps'])==125 and int(m['prompt_batch_size'])==8
assert int(m['group_size'])==4 and int(m['augmentation_views'])==2
assert int(m['gradient_boundaries'])==4 and int(m['policy_epochs'])==1
PY_CHECKPOINT
  "$PY" scripts/audit_rl_training_activity.py \
    --source "$SOURCE" --checkpoint "$checkpoint" \
    --metadata "$out/rl_run.json" --metrics "$out/training_metrics.jsonl" \
    --objective reinforce --expected-checkpoint-step "$step" \
    --expected-total-steps "$STEPS" \
    --output "$out/activity_audit_step_$step.json" >/dev/null
}

train_arm() {
  local arm="$1" bonus="$2"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$STEPS" "$bonus" 2>/dev/null; then return; fi
  test ! -e "$out/rl_run.json" || {
    echo "refusing to overwrite incomplete hierarchical arm: $arm" >&2; exit 1;
  }
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_$arm" \
      --steps "$STEPS" --policy-epochs 1 --prompt-batch-size 8 --group-size 4 \
      --augmentation-views 2 --augmentation-view-mode full \
      --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 \
      --generalization-advantage-coef 1 --local-advantage-coef 1 \
      --exact-reward-mode content_only --decoded-exact-bonus-weight "$bonus" \
      --token-objective reinforce --optimizer adamw --learning-rate 1e-6 \
      --sft-coef 0.25 --position-coef 1 --entropy-coef 0.001 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 25 --checkpoint-keep 6 \
      --max-grad-norm 1 --seed "$TRAIN_SEED" --wandb-project ARC-2026-DRM-RL \
      --wandb-mode online --disable-compile
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$step" "$bonus"
  done
}

for arm in "${ARMS[@]}"; do train_arm "$arm" "$(bonus_for "$arm")"; done

metrics_valid() {
  local path="$1" checkpoint="$2" step="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$checkpoint" "$step" <<'PY_METRICS'
import collections,json,math,sys
from pathlib import Path
path=Path(sys.argv[1]); x=json.load(open(path)); metrics=x['metrics']
assert x['checkpoint']==sys.argv[2] and int(x['step'])==int(sys.argv[3])
for group in ('ARC','ARC/arc15_hard100','ARC/arc2_full120'):
 for k in (1,2,5,10,32): assert math.isfinite(float(metrics[f'{group}/pass@{k}']))
queries=json.load(open(path.parent/'evaluators/ARC/candidate_diagnostics.json'))['queries']
assert len(queries)==272
assert collections.Counter(q['task_group'] for q in queries)=={
 'arc15_hard100':100,'arc2_full120':172}
PY_METRICS
}

evaluate_one() {
  local arm="$1" step="$2"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  local out="$RUN_ROOT/evals/$arm/airv32"
  local metrics="$out/step_$step/metrics.json"
  if ! metrics_valid "$metrics" "$checkpoint" "$step" 2>/dev/null; then
    test ! -e "$metrics" || { echo "invalid existing metrics: $metrics" >&2; exit 1; }
    mkdir -p "$out"
    env DISABLE_COMPILE=1 "$PY" -u evaluate_checkpoint.py \
      --config-name "$EVAL_CONFIG" --checkpoint "$checkpoint" \
      --output-dir "$out" --step "$step" global_batch_size="$EVAL_BATCH" \
      "data_paths=[$EVAL_DATA]" "data_paths_test=[$EVAL_DATA]" \
      eval_seed="$EVAL_SEED" arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,32]"
  fi
  metrics_valid "$metrics" "$checkpoint" "$step"
}

for arm in "${ARMS[@]}"; do
  for step in "${MILESTONES[@]}"; do evaluate_one "$arm" "$step"; done
done
touch "$RUN_ROOT/HIERARCHICAL_REWARD_GPU_EVALUATIONS_COMPLETE"

for arm in "${ARMS[@]}"; do
  for step in "${MILESTONES[@]}"; do
    candidate="$RUN_ROOT/evals/$arm/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$FRESH/evals/fresh_content_only/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$candidate" \
      --output "$RUN_ROOT/analysis/fresh_vs_${arm}_step${step}.json" \
      --paired-samples 100000 --seed "$EVAL_SEED"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$DECODED/evals/decoded_exact/airv32/step_$step/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$candidate" \
      --output "$RUN_ROOT/analysis/decoded_vs_${arm}_step${step}.json" \
      --paired-samples 100000 --seed "$EVAL_SEED"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]
for arm,bonus in (('bonus025',.25),('bonus050',.5),('bonus100',1.0)):
 for step in (25,125):
  x=json.load(open(root/f'evals/{arm}/airv32/step_{step}/metrics.json'))
  m=x['metrics']
  rows.append({'arm':arm,'bonus':bonus,'step':step,
    **{f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)},
    **{f'arc15_pass@{k}':m[f'ARC/arc15_hard100/pass@{k}'] for k in (1,2,5,10,32)},
    **{f'arc2_pass@{k}':m[f'ARC/arc2_full120/pass@{k}'] for k in (1,2,5,10,32)}})
(root/'summary.json').write_text(json.dumps({
 'status':'complete','suite':'ARC-1.5 hard100 plus ARC-2 full120',
 'airv':32,'rows':rows},indent=2,sort_keys=True)+'\n')
PY_SUMMARY
touch "$RUN_ROOT/HIERARCHICAL_REWARD_COMPLETE"
echo "[$(date -Is)] hierarchical exact-bonus screen complete"
