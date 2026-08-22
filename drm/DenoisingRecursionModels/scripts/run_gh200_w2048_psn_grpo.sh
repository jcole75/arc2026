#!/usr/bin/env bash
set -euo pipefail

# Conditional PSN-inspired noisy-sampler/clean-learner GRPO. The frozen
# support-only frontier chooses scope/scale; a nonzero guarded winner licenses
# this matched clean-versus-noisy treatment. Query labels are first touched by
# the fixed full-suite evaluation after both arms finish training.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_psn_frontier_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
FRONTIER="${DRM_FRONTIER_RUN:-$BASE/runs/drm_w2048_conjoint50k_parameter_noise_frontier_20260811}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_psn_grpo_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$FRONTIER/PARAMETER_NOISE_FRONTIER_COMPLETE}"
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
RL_STEPS="${DRM_PSN_RL_STEPS:-125}"
RL_SEED="${DRM_PSN_RL_SEED:-826812}"
EVAL_SEED=20260808
EVAL_BATCH="${DRM_EVAL_BATCH_SIZE:-}"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for frozen parameter-noise frontier"
  sleep 60
done
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
  2>/dev/null | grep -q .; do
  echo "[$(date -Is)] frontier complete; waiting for CUDA context exit"
  sleep 10
done

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" "$FRONTIER/summary.json" \
  "$TRAIN_DATA/eval_suite_manifest.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$BATCH_RUN/summary.json"; do
  test -s "$path" || { echo "missing PSN input: $path" >&2; exit 1; }
done

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/evals" "$RUN_ROOT/batch_screen" \
  "$RUN_ROOT/wandb" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another PSN launcher owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export DISABLE_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
source "$BASE/secrets.env" 2>/dev/null || true

read -r NOISE_STD NOISE_SCOPE SELECTED_ARM GATE < <(
  "$PY" - "$FRONTIER/summary.json" <<'PY_GATE'
import json,sys
x=json.load(open(sys.argv[1])); s=x['selected']
assert x['status']=='complete' and x['model_updates']==0
assert x['query_labels_loaded'] is False
scope=str(s['noise_scope']); std=float(s['relative_std'])
assert scope in {'all','mlp'} and std>=0
gate=int(bool(s['quality_guard_passed']) and std>0)
print(std,scope,s['name'],gate)
PY_GATE
)

if test "$GATE" != 1; then
  cat >"$RUN_ROOT/SKIPPED.txt" <<EOF
status=skipped
reason=frozen support-only frontier selected no guarded nonzero arm
selected_arm=$SELECTED_ARM
selected_relative_std=$NOISE_STD
selected_scope=$NOISE_SCOPE
EOF
  touch "$RUN_ROOT/PSN_FORMAL_SKIPPED" "$RUN_ROOT/PSN_FORMAL_TERMINAL"
  exit 0
fi

if test -z "$EVAL_BATCH"; then
  EVAL_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["recommended_inference_batch"])' "$BATCH_RUN/summary.json")"
fi
SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_drm_rl.py tests/test_train_drm_rl.py \
    tests/test_training_weight_noise.py tests/test_audit_rl_training_activity.py \
    -k 'psn or parameter_noise or truncated_importance'
  "$PY" -m py_compile models/drm_rl.py models/recursive_reasoning/rm.py \
    train_drm_rl.py scripts/audit_rl_training_activity.py
  bash -n scripts/run_gh200_w2048_psn_grpo.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2602.02555
method=PSN-inspired coherent noisy sampler, clean learner, upper truncated importance
paper_fidelity_note=DRM uses separate length-normalized token and position ratios, not LM sequence TIS
source=$SOURCE
source_sha256=$SOURCE_SHA
source_stage=50k annealed conjoint input/output denoising plus 100k-example TTT
frontier=$FRONTIER/summary.json
frontier_selected_arm=$SELECTED_ARM
noise_relative_std=$NOISE_STD
noise_scope=$NOISE_SCOPE
importance_cap=10
training_data=758 official support pairs only
dynamic_online_complete_augmentations=true
query_labels_loaded_during_training=false
rl_steps=$RL_STEPS
group_size=4
augmentation_views=2
optimizer=adamw
learning_rate=1e-6
full_evaluation=ARC-1.5 hard100 plus ARC-AGI-2 full120
EOF

# One-step label-free throughput screen for the gradient-bearing workload.
BATCH_SUMMARY="$RUN_ROOT/batch_screen/summary.json"
if ! test -s "$BATCH_SUMMARY"; then
  total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  for candidate in 4 8 12; do
    out="$RUN_ROOT/batch_screen/batch_$candidate"
    if ! env WANDB_MODE=disabled "$PY" -u train_drm_rl.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --data-path "$TRAIN_DATA" --output-dir "$out" \
      --run-name "psn_batch_screen_$candidate" --steps 1 \
      --prompt-batch-size "$candidate" --group-size 4 --augmentation-views 2 \
      --augmentation-view-mode full --local-advantage-coef 1 \
      --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
      --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
      --rollout-parameter-noise-relative-std 0 \
      --rollout-parameter-noise-scope all --psn-importance-cap 10 \
      --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
      --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
      --position-temperature 0.5 --gradient-boundaries 4 \
      --checkpoint-interval 1 --checkpoint-keep 1 --max-grad-norm 1 \
      --seed "$RL_SEED" --wandb-mode disabled --disable-compile; then
      echo "[$(date -Is)] excluding failed PSN prompt batch $candidate"
      find "$out" -depth -delete 2>/dev/null || true
    fi
  done
  "$PY" - "$RUN_ROOT/batch_screen" "$BATCH_SUMMARY" "$total_mib" <<'PY_BATCH'
import json,sys
from pathlib import Path
root,out,total=Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3])*1024**2
rows=[]
for batch in (4,8,12):
 p=root/f'batch_{batch}/training_metrics.jsonl'
 if not p.is_file(): continue
 x=json.loads(p.read_text().splitlines()[-1]); peak=float(x['train/max_cuda_memory_allocated_gib'])*2**30
 assert float(x['rl/psn_token_log_ratio_abs']) < 1e-5,x['rl/psn_token_log_ratio_abs']
 rows.append({'prompt_batch':batch,'steps_per_second':float(x['train/steps_per_second']),
              'peak_cuda_memory_bytes':peak,'memory_headroom_fraction':1-peak/total})
eligible=[r for r in rows if r['memory_headroom_fraction']>=0.10]
assert eligible,rows
selected=max(eligible,key=lambda r:(r['steps_per_second'],r['prompt_batch']))
out.write_text(json.dumps({'status':'complete','selection_uses_reward_metrics':False,
 'minimum_memory_headroom_fraction':0.10,'candidates':rows,
 'selected_prompt_batch':selected['prompt_batch'],'selected':selected},indent=2,sort_keys=True)+'\n')
PY_BATCH
  for candidate in 4 8 12; do
    find "$RUN_ROOT/batch_screen/batch_$candidate" -depth -delete 2>/dev/null || true
  done
fi
PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_prompt_batch"])' "$BATCH_SUMMARY")"
echo "selected_prompt_batch=$PROMPT_BATCH" >>"$RUN_ROOT/manifest.txt"

train_arm() {
  local arm="$1" std="$2" scope="$3" out="$RUN_ROOT/arms/$1"
  if test -s "$out/step_$RL_STEPS" && test -s "$out/activity_audit.json"; then return; fi
  test ! -e "$out/rl_run.json" || { echo "refusing incomplete PSN arm $arm" >&2; exit 1; }
  mkdir -p "$out"
  env WANDB_MODE=online WANDB_DIR="$RUN_ROOT/wandb" "$PY" -u train_drm_rl.py \
    --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
    --data-path "$TRAIN_DATA" --output-dir "$out" \
    --run-name "$(basename "$RUN_ROOT")_${arm}" --steps "$RL_STEPS" \
    --prompt-batch-size "$PROMPT_BATCH" --group-size 4 --augmentation-views 2 \
    --augmentation-view-mode full --local-advantage-coef 1 \
    --generalization-advantage-coef 1 --generalization-minimum-weight 0.5 \
    --generalization-consistency-weight 0.25 --exact-reward-mode decoded \
    --rollout-parameter-noise-relative-std "$std" \
    --rollout-parameter-noise-scope "$scope" --psn-importance-cap 10 \
    --optimizer adamw --learning-rate 1e-6 --sft-coef 0.25 \
    --position-coef 1 --entropy-coef 0.001 --token-temperature 0.9 \
    --position-temperature 0.5 --gradient-boundaries 4 \
    --checkpoint-interval "$RL_STEPS" --checkpoint-keep 1 --max-grad-norm 1 \
    --seed "$RL_SEED" --wandb-project ARC-2026-DRM-RL \
    --wandb-mode online --disable-compile
  "$PY" - "$out/rl_run.json" "$std" "$scope" <<'PY_ARM_METADATA'
import json,sys
x=json.load(open(sys.argv[1])); expected_std=float(sys.argv[2]); scope=sys.argv[3]
assert float(x['rollout_parameter_noise_relative_std'])==expected_std
assert x['rollout_parameter_noise_scope']==scope
assert float(x['psn_importance_cap'])==10.0
assert 'cleared_before_clean_learner_replay' in x['rollout_parameter_noise_lifecycle']
assert int(x['policy_epochs'])==1 and x['token_objective']=='reinforce'
PY_ARM_METADATA
  local objective=reinforce; test "$std" = 0 || objective=psn
  "$PY" scripts/audit_rl_training_activity.py --source "$SOURCE" \
    --checkpoint "$out/step_$RL_STEPS" --metadata "$out/rl_run.json" \
    --metrics "$out/training_metrics.jsonl" --objective "$objective" \
    --expected-checkpoint-step "$RL_STEPS" --expected-total-steps "$RL_STEPS" \
    --expected-optimizer-updates "$RL_STEPS" --frozen-key-fragment input_denoiser \
    --output "$out/activity_audit.json" >/dev/null
}

metrics_valid() {
  local path="$1" expected_checkpoint="$2" views="$3"
  test -s "$path" || return 1
  "$PY" - "$path" "$expected_checkpoint" "$views" "$RL_STEPS" <<'PY_METRICS'
import json, math, sys
from collections import Counter
from pathlib import Path

path, checkpoint = Path(sys.argv[1]), Path(sys.argv[2])
views, step = int(sys.argv[3]), int(sys.argv[4])
payload = json.loads(path.read_text()); metrics = payload["metrics"]
assert int(payload["step"]) == step
assert Path(payload["checkpoint"]).resolve() == checkpoint.resolve()
for group in ("ARC", "ARC/arc15_hard100", "ARC/arc2_full120"):
    for cutoff in (1, 2, 5, 10, views):
        assert math.isfinite(float(metrics[f"{group}/pass@{cutoff}"]))
queries = json.loads(
    (path.parent / "evaluators/ARC/candidate_diagnostics.json").read_text()
)["queries"]
assert len(queries) == 272
assert Counter(row["task_group"] for row in queries) == {
    "arc15_hard100": 100, "arc2_full120": 172,
}
assert len({row["task_name"] for row in queries}) == 220
PY_METRICS
}

evaluate_arm() {
  local arm="$1" views="$2" checkpoint="$RUN_ROOT/arms/$1/step_$RL_STEPS"
  local data="$EVAL32"; test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$arm/airv$views"
  local metrics="$out/step_$RL_STEPS/metrics.json"
  if metrics_valid "$metrics" "$checkpoint" "$views" 2>/dev/null; then return; fi
  test ! -e "$metrics" || {
    echo "refusing invalid existing PSN metrics: $metrics" >&2; exit 1;
  }
  mkdir -p "$out"
  env WANDB_MODE=disabled "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
    --checkpoint "$checkpoint" --output-dir "$out" --step "$RL_STEPS" \
    global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
    "data_paths_test=[$data]" eval_seed="$EVAL_SEED" \
      arch.diffusion_inference_confidence_masking=false \
      "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
      +evaluators.0.save_view_diagnostics=true
  metrics_valid "$metrics" "$checkpoint" "$views"
}

train_arm clean_tis 0 all
train_arm psn "$NOISE_STD" "$NOISE_SCOPE"
evaluate_arm clean_tis 32
evaluate_arm psn 32

"$PY" - "$RUN_ROOT" "$RL_STEPS" <<'PY_COMPARE'
import json,sys
from pathlib import Path
root,step=Path(sys.argv[1]),int(sys.argv[2]); rows={}
for arm in ('clean_tis','psn'):
 p=root/f'evals/{arm}/airv32/step_{step}/metrics.json'; x=json.load(open(p)); m=x['metrics']
 rows[arm]={g:{f'pass@{k}':m[f'ARC/{g}/pass@{k}'] for k in (1,2,5,10,32)}
            for g in ('arc15_hard100','arc2_full120')}
 rows[arm]['combined']={f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)}
d={k:rows['psn']['combined'][k]-rows['clean_tis']['combined'][k] for k in rows['clean_tis']['combined']}
payload={'status':'airv32_complete','arms':rows,'psn_minus_clean_combined':d,
 'open_airv128':d['pass@2']>0 or d['pass@32']>0}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_COMPARE

OPEN128="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["open_airv128"]))' "$RUN_ROOT/summary.json")"
if test "$OPEN128" = 1; then
  evaluate_arm clean_tis 128
  evaluate_arm psn 128
fi

# Model endpoints and all evaluation artifacts remain reproducible; optimizer
# recovery states are post-training scratch once both arms and their selected
# evaluation ladder have validated.
if ! test -f "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"; then
  test -s "$RUN_ROOT/arms/clean_tis/step_$RL_STEPS"
  test -s "$RUN_ROOT/arms/psn/step_$RL_STEPS"
  test -s "$RUN_ROOT/summary.json"
  metrics_valid "$RUN_ROOT/evals/clean_tis/airv32/step_$RL_STEPS/metrics.json" \
    "$RUN_ROOT/arms/clean_tis/step_$RL_STEPS" 32
  metrics_valid "$RUN_ROOT/evals/psn/airv32/step_$RL_STEPS/metrics.json" \
    "$RUN_ROOT/arms/psn/step_$RL_STEPS" 32
  if test "$OPEN128" = 1; then
    metrics_valid "$RUN_ROOT/evals/clean_tis/airv128/step_$RL_STEPS/metrics.json" \
      "$RUN_ROOT/arms/clean_tis/step_$RL_STEPS" 128
    metrics_valid "$RUN_ROOT/evals/psn/airv128/step_$RL_STEPS/metrics.json" \
      "$RUN_ROOT/arms/psn/step_$RL_STEPS" 128
  fi
  find "$RUN_ROOT/arms" -type f -name 'training_state_step_*.pt' -delete
  touch "$RUN_ROOT/POSTTRAIN_RECOVERY_CLEANUP_COMPLETE"
fi
touch "$RUN_ROOT/PSN_FORMAL_COMPLETE" "$RUN_ROOT/PSN_FORMAL_TERMINAL"
