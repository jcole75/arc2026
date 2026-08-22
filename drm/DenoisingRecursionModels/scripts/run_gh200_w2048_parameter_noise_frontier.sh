#!/usr/bin/env bash
set -euo pipefail

# Frozen, support-only PSN scale screen.  This is serialized between the
# HolderPO full-suite run and the self-aware scheduler experiment so it cannot
# race either workload for the GH200.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_psn_frontier_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
SOURCE_DIR="$CONJOINT_RUN/ttt/input_denoising_lite_annealed_aux"
SOURCE_CONFIG="$SOURCE_DIR/all_config.yaml"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_6250"
DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
TEMPERATURE_ROOT="${DRM_TEMPERATURE_ROOT:-$BASE/runs/drm_w2048_mdp_multitemperature_frontier_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$TEMPERATURE_ROOT/MDP_MULTITEMPERATURE_FRONTIER_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_parameter_noise_frontier_20260811}"
PROMPTS="${DRM_PSN_PROMPTS:-64}"
PROMPT_BATCH="${DRM_PSN_PROMPT_BATCH:-}"
GROUP_SIZE="${DRM_PSN_GROUP_SIZE:-4}"
SEED="${DRM_PSN_SEED:-826811}"

if test "${DRM_PREFLIGHT_ONLY:-0}" != 1; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for MDP multi-temperature marker: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] temperature frontier complete; waiting for CUDA context exit"
    sleep 10
  done
fi

for path in "$PY" "$SOURCE_CONFIG" "$SOURCE_CHECKPOINT" \
  "$DATA/train/dataset.json"; do
  test -s "$path" || { echo "missing parameter-noise input: $path" >&2; exit 1; }
done

mkdir -p "$RUN_ROOT/arms" "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "parameter-noise launcher already owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export WANDB_MODE=disabled
export DISABLE_COMPILE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q \
    tests/test_parameter_noise_frontier.py \
    tests/test_training_weight_noise.py \
    tests/test_inference_perturbations.py \
    tests/test_rollout_temperature_frontier.py
  "$PY" -m py_compile \
    models/layers.py models/recursive_reasoning/rm.py \
    scripts/analyze_drm_parameter_noise_frontier.py
  bash -n scripts/run_gh200_w2048_parameter_noise_frontier.sh
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

SOURCE_SHA="$(sha256sum "$SOURCE_CHECKPOINT" | awk '{print $1}')"
cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
papers=https://arxiv.org/abs/2602.02555 https://arxiv.org/abs/2608.09805
method=frozen support-only coherent parameter-space rollout-noise frontier
source_checkpoint=$SOURCE_CHECKPOINT
source_checkpoint_sha256=$SOURCE_SHA
source_stage=width-2048 50k annealed conjoint input/output denoising then 100k-example TTT
source_selection=prespecified annealed conjoint treatment; no query-label selection in this screen
data=$DATA
data_scope=deterministic whole-task 20 percent support holdout
query_labels_loaded=false
model_updates=0
dynamic_online_complete_augmentations=true
prompts=$PROMPTS
prompt_batch=${PROMPT_BATCH:-auto_pending}
group_size=$GROUP_SIZE
token_temperature=0.9
position_temperature=0.5
relative_rms_arms=0 3e-4 1e-3 3e-3
noise_scopes=all recurrent attention+MLP matrices; MLP-only matrices
noise_lifecycle=one draw per rollout batch, coherent across every denoising boundary
quality_guards=at most 2pp trajectory-exact and 0.5pp cell-accuracy regression
selection=mixed exact groups, oracle group exact, unique completions, reward std, exact, smallest scale
formal_training_status=not authorized by this diagnostic; requires a passing support-only gate
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

# Rollout collection retains more state than the ordinary evaluator, so select
# its batch independently.  The screen is frozen, support-only, and selects on
# prompts/second plus a 10% VRAM-headroom guard; reward labels never enter the
# batch decision.
if test -z "$PROMPT_BATCH"; then
  BATCH_SCREEN="$RUN_ROOT/batch_screen"
  BATCH_SUMMARY="$BATCH_SCREEN/summary.json"
  mkdir -p "$BATCH_SCREEN"
  if ! "$PY" - "$BATCH_SUMMARY" "$SOURCE_SHA" <<'PY_BATCH_REUSE' 2>/dev/null
import json,sys
x=json.load(open(sys.argv[1]))
assert x['status']=='complete' and x['source_checkpoint_sha256']==sys.argv[2]
assert int(x['selected_prompt_batch']) in {16,32,48}
PY_BATCH_REUSE
  then
    total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
    for candidate in 16 32 48; do
      out="$BATCH_SCREEN/batch_$candidate"
      if test -f "$out/PARAMETER_NOISE_FRONTIER_COMPLETE"; then continue; fi
      if ! "$PY" -u scripts/analyze_drm_parameter_noise_frontier.py \
        --source-config "$SOURCE_CONFIG" \
        --load-checkpoint "$SOURCE_CHECKPOINT" \
        --expected-checkpoint-sha256 "$SOURCE_SHA" \
        --data-path "$DATA" --output-dir "$out" \
        --prompts "$candidate" --prompt-batch-size "$candidate" \
        --group-size "$GROUP_SIZE" --token-temperature 0.9 \
        --position-temperature 0.5 --holdout-fraction 0.20 --seed "$SEED" \
        --baseline-arm clean --maximum-exact-regression 1 \
        --maximum-cell-regression 1 --arm clean:0:all; then
        echo "[$(date -Is)] prompt batch $candidate failed and is excluded"
        find "$out" -depth -delete 2>/dev/null || true
      fi
    done
    "$PY" - "$BATCH_SCREEN" "$BATCH_SUMMARY" "$SOURCE_SHA" "$total_mib" <<'PY_BATCH_SELECT'
import json,sys
from pathlib import Path
root,out,source_sha,total_mib=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],float(sys.argv[4])
rows=[]
for batch in (16,32,48):
    path=root/f'batch_{batch}/arms/clean.json'
    if not path.is_file(): continue
    x=json.load(open(path)); peak=int(x['peak_cuda_memory_bytes']); runtime=float(x['runtime_seconds'])
    assert x['checkpoint_sha256']==source_sha and int(x['prompts'])==batch
    rows.append({'prompt_batch':batch,'rollout_rows':batch*int(x['group_size']),
                 'runtime_seconds':runtime,'prompts_per_second':batch/runtime,
                 'peak_cuda_memory_bytes':peak,
                 'memory_headroom_fraction':1-peak/(total_mib*1024**2)})
eligible=[row for row in rows if row['memory_headroom_fraction']>=0.10]
assert eligible, rows
selected=max(eligible,key=lambda row:(row['prompts_per_second'],row['prompt_batch']))
payload={'status':'complete','selection_uses_reward_metrics':False,
         'source_checkpoint_sha256':source_sha,'minimum_memory_headroom_fraction':0.10,
         'candidates':rows,'selected_prompt_batch':selected['prompt_batch'],'selected':selected}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_BATCH_SELECT
  fi
  PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_prompt_batch"])' "$BATCH_SUMMARY")"
fi
echo "selected_prompt_batch=$PROMPT_BATCH" >>"$RUN_ROOT/manifest.txt"

if ! test -f "$RUN_ROOT/PARAMETER_NOISE_FRONTIER_COMPLETE"; then
  "$PY" -u scripts/analyze_drm_parameter_noise_frontier.py \
    --source-config "$SOURCE_CONFIG" \
    --load-checkpoint "$SOURCE_CHECKPOINT" \
    --expected-checkpoint-sha256 "$SOURCE_SHA" \
    --data-path "$DATA" --output-dir "$RUN_ROOT" \
    --prompts "$PROMPTS" --prompt-batch-size "$PROMPT_BATCH" \
    --group-size "$GROUP_SIZE" --token-temperature 0.9 \
    --position-temperature 0.5 --holdout-fraction 0.20 --seed "$SEED" \
    --baseline-arm clean \
    --maximum-exact-regression 0.02 --maximum-cell-regression 0.005 \
    --arm clean:0:all \
    --arm all3e4:3e-4:all --arm all1e3:1e-3:all --arm all3e3:3e-3:all \
    --arm mlp3e4:3e-4:mlp --arm mlp1e3:1e-3:mlp --arm mlp3e3:3e-3:mlp
fi

"$PY" - "$RUN_ROOT/summary.json" "$SOURCE_SHA" "$PROMPTS" "$GROUP_SIZE" <<'PY_VALIDATE'
import json, math, sys
x=json.load(open(sys.argv[1]))
assert x['status']=='complete'
assert x['method']=='frozen_support_coherent_parameter_noise_frontier'
assert x['model_updates']==0 and x['query_labels_loaded'] is False
assert x['dynamic_online_complete_augmentations'] is True
assert x['checkpoint_sha256']==sys.argv[2]
assert x['prompts']==int(sys.argv[3]) and x['group_size']==int(sys.argv[4])
assert [(row['noise_scope'],row['relative_std']) for row in x['arms']]==[
 ('all',0.0),('all',3e-4),('all',1e-3),('all',3e-3),
 ('mlp',3e-4),('mlp',1e-3),('mlp',3e-3)]
for row in x['arms']:
    assert row['metrics']['groups']==int(sys.argv[3])
    assert row['metrics']['trajectories']==int(sys.argv[3])*int(sys.argv[4])
    for value in row['metrics'].values():
        if isinstance(value,float): assert math.isfinite(value)
    for realized in row['realized_noise']:
        assert math.isfinite(float(realized['realized_relative_rms']))
print(json.dumps(x['selected'],indent=2,sort_keys=True))
PY_VALIDATE

echo "[$(date -Is)] parameter-noise frontier complete"
