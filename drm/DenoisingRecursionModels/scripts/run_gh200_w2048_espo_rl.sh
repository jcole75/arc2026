#!/usr/bin/env bash
set -euo pipefail

# ESPO treats each sampled ARC grid as one sequence action. It caches a
# Monte-Carlo ELBO behavior score, then reuses that rollout batch with clipped
# sequence ratios and an optional frozen-source k2 anchor.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_espo_rl_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
PREDECESSOR="${DRM_PREDECESSOR_RUN:-$BASE/runs/drm_w2048_step1600k_ttt5k_fixed_raster_grpo_20260810}"
ROW_RUN="$BASE/runs/drm_w2048_step1600k_ttt5k_row_aligned_grpo_20260809"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_ttt5k_espo_20260810}"
UPSTREAM="$BASE/runs/drm_w2048_step1600k_dynamic_lr_ttt_airv_20260808"
TRAIN_DATA="$BASE/data/arc2_holdout30_aug0_seed626262"
SUITES="$UPSTREAM/suites"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval
RL_STEPS="${DRM_RL_STEPS:-100}"
PROMPT_BATCH_SETTING="${DRM_RL_PROMPT_BATCH:-auto}"
GROUP_SIZE="${DRM_RL_GROUP_SIZE:-4}"
RL_LR="${DRM_RL_LR:-1e-6}"
RL_SEED="${DRM_RL_SEED:-251203759}"
EVAL_SEED="${DRM_EVAL_SEED:-20260808}"
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-192}"
MILESTONES=(50 100)

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/diagnostics" \
  "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

while ! test -f "$PREDECESSOR/FIXED_RASTER_GRPO_COMPLETE"; do
  echo "[$(date -Is)] waiting for fixed-raster GRPO predecessor"
  sleep 60
done

if ! test -f "$RUN_ROOT/ESPO_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    -k 'espo'
  "$PY" -m py_compile models/drm_rl.py train_drm_rl.py
  bash -n scripts/run_gh200_w2048_espo_rl.sh
  touch "$RUN_ROOT/ESPO_PREFLIGHT_COMPLETE"
fi

eval "$("$PY" - "$ROW_RUN/source_selection.json" <<'PY_SOURCE'
import json,shlex,sys
from pathlib import Path
s=json.load(open(sys.argv[1])); w=s['winner']
assert s['selection_uses_query_labels'] is True and s['deployable_selection'] is False
print('SOURCE_CHECKPOINT='+shlex.quote(w['checkpoint']))
print('SOURCE_STEP='+shlex.quote(str(w['step'])))
print('SOURCE_CONFIG='+shlex.quote(str(Path(w['checkpoint']).parent/'all_config.yaml')))
PY_SOURCE
)"
test -s "$SOURCE_CHECKPOINT"; test -s "$SOURCE_CONFIG"
test -s "$TRAIN_DATA/train/dataset.json"
test -s "$SUITES/aug32/eval_suite_manifest.json"
test -s "$SUITES/aug128/eval_suite_manifest.json"

# Before committing the GH200 to the formal four-arm screen, measure the exact
# StableDRL workload at several prompt batches.  Select by observed rollout-row
# throughput, then memory headroom, rather than assuming that the largest batch
# is fastest.  Each probe is one real optimizer cycle with the same G=4, two
# inner updates, two ELBO masks, width-2048 checkpoint, and bf16 runtime.
if test "$PROMPT_BATCH_SETTING" = auto; then
  BATCH_SCREEN="$RUN_ROOT/batch_screen"
  mkdir -p "$BATCH_SCREEN"
  for candidate in 8 16 24; do
    probe="$BATCH_SCREEN/prompt${candidate}"
    if ! test -s "$probe/step_1"; then
      if test -e "$probe/rl_run.json"; then
        echo "incomplete ESPO batch probe exists; refusing overwrite: $probe" >&2
        exit 1
      fi
      mkdir -p "$probe"
      if ! env DISABLE_COMPILE=1 WANDB_MODE=disabled \
        "$PY" -u train_drm_rl.py \
          --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
          --data-path "$TRAIN_DATA" --output-dir "$probe" \
          --run-name "espo_stabledrl_batch_probe_${candidate}" \
          --steps 1 --prompt-batch-size "$candidate" --group-size "$GROUP_SIZE" \
          --augmentation-views 1 --token-objective espo --espo-iterations 2 \
          --espo-mask-samples 2 --espo-kl-coef 0.01 \
          --espo-surrogate-mode stable_drl --stable-drl-log-clip 5 \
          --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0 \
          --position-coef 0 --entropy-coef 0 --on-policy-elbo-coef 0 \
          --token-temperature 0.9 --position-temperature 0.5 \
          --gradient-boundaries 4 --checkpoint-interval 1 --checkpoint-keep 1 \
          --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
          --wandb-mode disabled >"$probe/probe.log" 2>&1; then
        touch "$probe/FAILED"
      fi
    fi
  done
  "$PY" - "$BATCH_SCREEN" "$GROUP_SIZE" <<'PY_BATCH_SELECT'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); group=int(sys.argv[2]); rows=[]
for probe in sorted(root.glob('prompt*')):
    batch=int(probe.name.removeprefix('prompt'))
    metrics=probe/'training_metrics.jsonl'
    if not (probe/'step_1').is_file() or not metrics.is_file():
        rows.append({'prompt_batch':batch,'status':'failed'})
        continue
    last=json.loads(metrics.read_text().splitlines()[-1])
    steps_s=float(last['train/steps_per_second'])
    rows.append({'prompt_batch':batch,'status':'passed',
      'rollout_rows':batch*group,'steps_per_second':steps_s,
      'rollout_rows_per_second':batch*group*steps_s,
      'max_cuda_memory_allocated_gib':float(last['train/max_cuda_memory_allocated_gib']),
      'max_cuda_memory_reserved_gib':float(last['train/max_cuda_memory_reserved_gib'])})
passed=[r for r in rows if r['status']=='passed']
if not passed: raise SystemExit('every ESPO prompt-batch probe failed')
# Preserve at least 8 GiB of the 96-GiB GH200 for allocator/transient variance.
safe=[r for r in passed if r['max_cuda_memory_reserved_gib'] <= 88.0] or passed
winner=max(safe,key=lambda r:(r['rollout_rows_per_second'],-r['max_cuda_memory_reserved_gib']))
payload={'selection':'max measured rollout rows/s with >=8 GiB headroom when available',
 'rows':rows,'winner':winner}
(root/'selection.json').write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
PY_BATCH_SELECT
  PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"]["prompt_batch"])' "$BATCH_SCREEN/selection.json")"
else
  PROMPT_BATCH="$PROMPT_BATCH_SETTING"
fi

cat > "$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
host=$(hostname)
paper=https://arxiv.org/abs/2512.03759
official_code=https://github.com/ML-GSAI/ESPO
protocol=one fresh sequence-ELBO update vs two cached updates without and with frozen-reference k2
source_checkpoint=$SOURCE_CHECKPOINT
source_ttt_step=$SOURCE_STEP
source_selection_uses_query_labels=true
source_selection_deployable=false
training_split=support-derived train only
query_split=held-out evaluation only
action=entire sampled ARC completion as one sequence
advantage=leave-one-out reward without group standard deviation
forward_estimator=two-node Gauss-Legendre time quadrature with stochastic masks
rl_steps=$RL_STEPS
rl_learning_rate=$RL_LR
rl_prompt_batch=$PROMPT_BATCH
prompt_batch_selection=$PROMPT_BATCH_SETTING
prompt_batch_screen=$RUN_ROOT/batch_screen/selection.json
rl_group_size=$GROUP_SIZE
rl_rollout_rows_per_batch=$((PROMPT_BATCH * GROUP_SIZE))
selection=AIRV32 pass@2 then pass@32 pass@1 pass@5 pass@10 cell
EOF

validate_checkpoint() {
  local arm="$1" step="$2" iterations="$3" kl="$4" mode="$5"
  local checkpoint="$RUN_ROOT/arms/$arm/step_$step"
  test -s "$checkpoint" || return 1
  "$PY" - "$checkpoint" "$RUN_ROOT/arms/$arm/rl_run.json" \
    "$SOURCE_CHECKPOINT" "$step" "$RL_STEPS" "$iterations" "$kl" "$mode" <<'PY_VALIDATE'
import json,sys,torch
checkpoint,metadata_path,source,step,total,iterations,kl,mode=sys.argv[1:]
m=json.load(open(metadata_path)); p=torch.load(checkpoint,map_location='cpu',weights_only=False)
assert m['load_checkpoint']==source and m['token_objective']=='espo'
assert m['algorithm']=='ESPO clipped sequence-ELBO policy optimization'
assert m['augmentation_views']==1 and m['espo_mask_samples']==2
assert m['espo_advantage']=='leave_one_out_reward_without_std_normalization'
assert int(m['espo_iterations'])==int(iterations)
assert float(m['espo_kl_coef'])==float(kl)
assert m['espo_surrogate_mode']==mode
assert int(p['step'])==int(step) and int(p['total_steps'])==int(total)
PY_VALIDATE
}

train_arm() {
  local arm="$1" iterations="$2" kl="$3" mode="$4"
  local out="$RUN_ROOT/arms/$arm"
  if validate_checkpoint "$arm" "$RL_STEPS" "$iterations" "$kl" "$mode" 2>/dev/null; then
    echo "[$(date -Is)] reusing arm=$arm"; return
  fi
  if test -e "$out/rl_run.json"; then
    echo "incomplete ESPO arm exists; refusing overwrite: $out" >&2; exit 1
  fi
  mkdir -p "$out"
  env DISABLE_COMPILE=1 WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" \
    "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE_CHECKPOINT" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "$(basename "$RUN_ROOT")_${arm}" \
      --steps "$RL_STEPS" --prompt-batch-size "$PROMPT_BATCH" \
      --group-size "$GROUP_SIZE" --augmentation-views 1 \
      --token-objective espo --espo-iterations "$iterations" \
      --espo-mask-samples 2 --espo-kl-coef "$kl" \
      --espo-surrogate-mode "$mode" --stable-drl-log-clip 5 \
      --espo-clip-low 0.2 --espo-clip-high 0.2 \
      --optimizer adam_atan2 --learning-rate "$RL_LR" --sft-coef 0 \
      --position-coef 0 --entropy-coef 0 --on-policy-elbo-coef 0 \
      --token-temperature 0.9 --position-temperature 0.5 \
      --gradient-boundaries 4 --checkpoint-interval 50 --checkpoint-keep 2 \
      --max-grad-norm 1.0 --seed "$RL_SEED" --disable-compile \
      --wandb-project ARC-2026-DRM-RL
  for step in "${MILESTONES[@]}"; do
    validate_checkpoint "$arm" "$step" "$iterations" "$kl" "$mode"
  done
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
  local out="$RUN_ROOT/evals/$arm/$remasking/airv$views"
  local metrics="$out/step_$step/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$step" "$views"; then return; fi
  mkdir -p "$out"; local confidence=false
  test "$remasking" = confidence && confidence=true
  env DISABLE_COMPILE=1 TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache" \
    "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
      --checkpoint "$checkpoint" --output-dir "$out" --step "$step" \
      global_batch_size="$EVAL_BATCH" "data_paths=[$SUITES/aug$views]" \
      "data_paths_test=[$SUITES/aug$views]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking="$confidence" \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]"
  metrics_valid "$metrics" "$checkpoint" "$step" "$views"
}

evaluate_one control random 32 "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
train_arm elbo_one_update 1 0 conditional_grpo
train_arm espo_two_no_kl 2 0 conditional_grpo
train_arm espo_two_k2 2 0.01 conditional_grpo
train_arm stable_drl_two_k2 2 0.01 stable_drl
for arm in elbo_one_update espo_two_no_kl espo_two_k2 stable_drl_two_k2; do
  for step in "${MILESTONES[@]}"; do
    evaluate_one "$arm" random 32 "$RUN_ROOT/arms/$arm/step_$step" "$step"
  done
done

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[]; group='ARC/arc2_holdout30'
for arm in ('control','elbo_one_update','espo_two_no_kl','espo_two_k2','stable_drl_two_k2'):
    for path in sorted((root/f'evals/{arm}/random/airv32').glob('step_*/metrics.json')):
        x=json.loads(path.read_text()); m=x['metrics']; step=int(path.parent.name[5:])
        iterations=0 if arm=='control' else (1 if arm=='elbo_one_update' else 2)
        rows.append({'arm':arm,'rollout_batches':0 if arm=='control' else step,
          'optimizer_updates':0 if arm=='control' else step*iterations,
          'checkpoint':x['checkpoint'],
          **{f'pass@{k}':float(m[f'{group}/pass@{k}']) for k in (1,2,5,10,32)},
          'cell_accuracy':float(m['all']['accuracy']),
          'shape_accuracy':m['all'].get('shape_accuracy')})
def key(r): return tuple(r[f'pass@{k}'] for k in (2,32,1,5,10))+(r['cell_accuracy'],)
winners={arm:max((r for r in rows if r['arm']==arm),key=key)
  for arm in ('elbo_one_update','espo_two_no_kl','espo_two_k2','stable_drl_two_k2')}
summary={'selection':'pass@2, pass@32, pass@1, pass@5, pass@10, cell',
 'rows':rows,'arm_winners':winners,'winner':max(winners.values(),key=key),
 'causal_contrasts':{'cached_reuse':'elbo_one_update vs espo_two_no_kl',
                     'reference_k2':'espo_two_no_kl vs espo_two_k2',
                     'stabilization':'espo_two_k2 vs stable_drl_two_k2'}}
(root/'airv32_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(root/'winner.json').write_text(json.dumps(summary['winner'],indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY_SUMMARY

for arm in elbo_one_update espo_two_no_kl espo_two_k2 stable_drl_two_k2; do
  eval "$("$PY" - "$RUN_ROOT/airv32_summary.json" "$arm" <<'PY_WIN'
import json,shlex,sys
w=json.load(open(sys.argv[1]))['arm_winners'][sys.argv[2]]
print('ARM_STEP='+shlex.quote(str(w['rollout_batches'])))
print('ARM_CHECKPOINT='+shlex.quote(w['checkpoint']))
PY_WIN
)"
  for remasking in random confidence; do
    evaluate_one control "$remasking" 128 "$SOURCE_CHECKPOINT" "$SOURCE_STEP"
    evaluate_one "$arm" "$remasking" 128 "$ARM_CHECKPOINT" "$ARM_STEP"
    "$PY" scripts/compare_arc_candidate_ranks.py \
      --control "$RUN_ROOT/evals/control/$remasking/airv128/step_$SOURCE_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --treatment "$RUN_ROOT/evals/$arm/$remasking/airv128/step_$ARM_STEP/evaluators/ARC/candidate_diagnostics.json" \
      --output "$RUN_ROOT/diagnostics/control_vs_${arm}_${remasking}_airv128.json"
  done
done

touch "$RUN_ROOT/ESPO_COMPLETE"
echo "[$(date -Is)] ESPO screen complete"
