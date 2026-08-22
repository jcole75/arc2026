#!/usr/bin/env bash
set -euo pipefail

# Co-GRPO-inspired frozen schedule-action diagnostic.  It first selects an
# inference timestep skew on held-out official support rows, then evaluates the
# selected skew against the historical quadratic schedule on the full suites.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_schedule_frontier_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
PSN_RUN="${DRM_PSN_RUN:-$BASE/runs/drm_w2048_conjoint50k_psn_grpo_20260811}"
BATCH_RUN="${DRM_BATCH_SCREEN_RUN:-$BASE/runs/drm_w2048_inference_batch_screen_20260810}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$PSN_RUN/PSN_FORMAL_TERMINAL}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_timestep_skew_frontier_20260811}"
SOURCE="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux/all_config.yaml"
TRAIN_DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
EVAL32="$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808"
EVAL128="$BASE/data/arc15_hard100_arc2_full120_aug128_seed20260808"
CONFIG=cfg_full_ttt_airv_support_w2048_c4_elastic_edit_input_denoising_arc15_arc2full_eval
SEED=826813

if test "${DRM_PREFLIGHT_ONLY:-0}" != 1; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for PSN terminal marker: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] predecessor complete; waiting for CUDA context exit"
    sleep 10
  done
fi

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$TRAIN_DATA/train/dataset.json" "$EVAL32/eval_suite_manifest.json" \
  "$EVAL128/eval_suite_manifest.json" "$BATCH_RUN/summary.json"; do
  test -s "$path" || { echo "missing timestep-frontier input: $path" >&2; exit 1; }
done

mkdir -p "$RUN_ROOT/evals" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "timestep-skew launcher already owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export WANDB_MODE=disabled
export DISABLE_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_diffusion_scheduler.py \
    tests/test_rollout_temperature_frontier.py
  "$PY" -m py_compile diffusion/schedulers.py \
    models/recursive_reasoning/rm.py \
    scripts/analyze_drm_rollout_temperature_frontier.py
  bash -n scripts/run_gh200_w2048_timestep_skew_frontier.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi
if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

SOURCE_SHA="$(sha256sum "$SOURCE" | awk '{print $1}')"
if ! test -f "$RUN_ROOT/TIMESTEP_SKEW_SUPPORT_FRONTIER_COMPLETE"; then
  "$PY" -u scripts/analyze_drm_rollout_temperature_frontier.py \
    --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
    --expected-checkpoint-sha256 "$SOURCE_SHA" \
    --data-path "$TRAIN_DATA" --output-dir "$RUN_ROOT/support_frontier" \
    --prompts 94 --prompt-group-quotas arc15_hard100=47,arc2_full120=47 \
    --max-prompts-per-task 3 --prompt-batch-size 16 \
    --throughput-screen-batches 4,8,16 --group-size 4 \
    --holdout-fraction 0.20 --maximum-exact-regression 0.02 \
    --maximum-cell-regression 0.005 --seed "$SEED" \
    --baseline-arm skew2 \
    --arm skew05:0.9:0.5:0:vocab_max:0.5 \
    --arm skew1:0.9:0.5:0:vocab_max:1 \
    --arm skew2:0.9:0.5:0:vocab_max:2 \
    --arm skew3:0.9:0.5:0:vocab_max:3 \
    --arm skew4:0.9:0.5:0:vocab_max:4
  touch "$RUN_ROOT/TIMESTEP_SKEW_SUPPORT_FRONTIER_COMPLETE"
fi

read -r SELECTED_ARM SELECTED_SKEW < <(
  "$PY" - "$RUN_ROOT/support_frontier/summary.json" <<'PY_SELECT'
import json,sys
x=json.load(open(sys.argv[1])); s=x['selected']
assert x['status']=='complete' and x['model_updates']==0
assert x['query_labels_loaded'] is False
assert x['selection_scope']=='held_out_official_support_reconstruction_only'
assert x['prompt_group_quotas']=={'arc15_hard100':47,'arc2_full120':47}
assert int(x['maximum_selected_prompts_per_task'])<=3
print(s['name'],s['timestep_skew_exponent'])
PY_SELECT
)

EVAL_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["recommended_inference_batch"])' "$BATCH_RUN/summary.json")"
evaluate_skew() {
  local arm="$1" skew="$2" views="$3" data="$EVAL32"
  test "$views" = 128 && data="$EVAL128"
  local out="$RUN_ROOT/evals/$arm/airv$views"
  local metrics="$out/step_6250/metrics.json"
  test -s "$metrics" && return
  mkdir -p "$out"
  "$PY" -u evaluate_checkpoint.py --config-name "$CONFIG" \
    --checkpoint "$SOURCE" --output-dir "$out" --step 6250 \
    global_batch_size="$EVAL_BATCH" "data_paths=[$data]" \
    "data_paths_test=[$data]" eval_seed=20260808 \
    arch.diffusion_inference_confidence_masking=false \
    arch.diffusion_inference_timestep_skew_exponent="$skew" \
    "evaluators.0.pass_Ks=[1,2,5,10,$views]" \
    +evaluators.0.save_view_diagnostics=true
}

evaluate_skew skew2 2 32
evaluate_skew "$SELECTED_ARM" "$SELECTED_SKEW" 32
"$PY" - "$RUN_ROOT" "$SELECTED_ARM" "$SELECTED_SKEW" <<'PY_SUMMARY'
import json,sys
from pathlib import Path
root,arm,skew=Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]); rows={}
for name in ('skew2',arm):
 p=root/f'evals/{name}/airv32/step_6250/metrics.json'; m=json.load(open(p))['metrics']
 rows[name]={f'pass@{k}':m[f'ARC/pass@{k}'] for k in (1,2,5,10,32)}
delta={k:rows[arm][k]-rows['skew2'][k] for k in rows['skew2']}
payload={'status':'airv32_complete','support_selected_arm':arm,
 'support_selected_skew':skew,'historical_skew':2.0,'combined':rows,
 'selected_minus_historical':delta,
 'open_matched_airv128':arm!='skew2' and (delta['pass@2']>0 or delta['pass@32']>0)}
(root/'summary.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SUMMARY

OPEN128="$($PY -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["open_matched_airv128"]))' "$RUN_ROOT/summary.json")"
if test "$OPEN128" = 1; then
  evaluate_skew skew2 2 128
  evaluate_skew "$SELECTED_ARM" "$SELECTED_SKEW" 128
fi
touch "$RUN_ROOT/TIMESTEP_SKEW_FRONTIER_COMPLETE" \
  "$RUN_ROOT/TIMESTEP_SKEW_FRONTIER_TERMINAL"
