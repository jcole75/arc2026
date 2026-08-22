#!/usr/bin/env bash
set -euo pipefail

# Frozen support-only inpainting-guided exploration diagnostic.  This does not
# train on revealed cells; it measures whether hints rescue all-wrong groups
# beyond a compute-matched extra-rollout control before any hybrid update is
# considered.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_igpo_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
CONJOINT_RUN="${DRM_CONJOINT_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
SOURCE="$CONJOINT_RUN/ttt/source/step_6250"
SOURCE_CONFIG="$CONJOINT_RUN/ttt/source/all_config.yaml"
SOURCE_SHA="6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca"
DATA="$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_conjoint50k_timestep_skew_frontier_20260811/TIMESTEP_SKEW_FRONTIER_COMPLETE}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_igpo_support_diagnostic_20260811}"
PROMPT_BATCH="${DRM_PROMPT_BATCH:-}"

if test "${DRM_PREFLIGHT_ONLY:-0}" != 1; then
  while ! test -f "$WAIT_MARKER"; do
    echo "[$(date -Is)] waiting for predecessor: $WAIT_MARKER"
    sleep 60
  done
  while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits \
    2>/dev/null | grep -q .; do
    echo "[$(date -Is)] predecessor complete; waiting for CUDA context exit"
    sleep 10
  done
fi

for path in "$PY" "$SOURCE" "$SOURCE_CONFIG" \
  "$DATA/train/all__inputs.npy" "$DATA/identifiers.json"; do
  test -s "$path" || { echo "missing IGPO diagnostic input: $path" >&2; exit 1; }
done
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c -

mkdir -p "$RUN_ROOT/torchinductor_cache"
exec 9>"$RUN_ROOT/launcher.lock"
flock -n 9 || { echo "another IGPO diagnostic owns the launcher lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"
export WANDB_MODE=disabled
export DISABLE_COMPILE=1
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! test -f "$RUN_ROOT/PREFLIGHT_COMPLETE"; then
  bash -n scripts/run_gh200_w2048_igpo_diagnostic.sh
  "$PY" -m py_compile train_drm_rl.py \
    scripts/analyze_drm_inpainting_guided_exploration.py
  CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
    tests/test_inpainting_guided_exploration.py \
    tests/test_train_drm_rl.py -k \
    'inpainting or fixed_output_hints or rollout_updates_and_records_clocks'
  touch "$RUN_ROOT/PREFLIGHT_COMPLETE"
fi

cat >"$RUN_ROOT/manifest.txt" <<EOF
run_id=$(basename "$RUN_ROOT")
started_at=$(date -Is)
paper=https://arxiv.org/abs/2509.10396
method=frozen support-only inpainting-guided exploration diagnostic
source_checkpoint=$SOURCE
source_sha256=$SOURCE_SHA
source_stage=width-2048 ordinary TTT-6250 checkpoint
data=$DATA
selection_scope=held-out official support reconstruction only
query_labels_loaded=false
model_updates=0
dynamic_online_complete_augmentations=true
group_size=4
prompts=94
prompt_group_quotas=arc15_hard100:47 arc2_full120:47
max_prompts_per_task=3
hint_fractions=0.05 0.10 0.20 0.40
hint_boundaries=0.25 0.50 0.75 of denoising trajectory
hint_geometry=four-connected color-cell chunks; no padding or structural tokens
control=independent compute-matched ordinary rollout group
promotion_gate=positive all-wrong rescue over extra-rollout control
policy_status=diagnostic only; hinted positions have no training likelihood
EOF

if test "${DRM_PREFLIGHT_ONLY:-0}" = 1; then exit 0; fi

# Select the formal batch strictly by throughput with at least 10% VRAM
# headroom.  The pilot uses only one hint arm; accuracy never enters selection.
if test -z "$PROMPT_BATCH"; then
  SCREEN="$RUN_ROOT/batch_screen"
  mkdir -p "$SCREEN"
  total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  for candidate in 8 16 32; do
    output="$SCREEN/batch_$candidate"
    if test -f "$output/summary.json"; then continue; fi
    if ! "$PY" -u scripts/analyze_drm_inpainting_guided_exploration.py \
      --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
      --expected-checkpoint-sha256 "$SOURCE_SHA" --data-path "$DATA" \
      --output-dir "$output" --prompts "$candidate" \
      --prompt-batch-size "$candidate" --group-size 4 \
      --max-prompts-per-task 3 --hint-fractions 0.20 \
      --hint-boundary-fractions 0.25,0.50,0.75 --seed 826111; then
      find "$output" -depth -delete 2>/dev/null || true
    fi
  done
  "$PY" - "$SCREEN" "$SCREEN/summary.json" "$total_mib" <<'PY_SELECT'
import json,sys
from pathlib import Path
root,out,total=Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3])*1024**2
rows=[]
for batch in (8,16,32):
    path=root/f'batch_{batch}/summary.json'
    if not path.is_file(): continue
    x=json.load(open(path)); runtime=sum(float(a['runtime_seconds']) for a in x['arms'])
    rows.append({'prompt_batch':batch,'runtime_seconds':runtime,
                 'arm_prompts_per_second':3*batch/runtime,
                 'peak_cuda_memory_bytes':int(x['peak_cuda_memory_bytes']),
                 'memory_headroom_fraction':1-int(x['peak_cuda_memory_bytes'])/total})
eligible=[row for row in rows if row['memory_headroom_fraction']>=0.10]
assert eligible, rows
selected=max(eligible,key=lambda row:(row['arm_prompts_per_second'],row['prompt_batch']))
payload={'status':'complete','selection_uses_reward_metrics':False,'candidates':rows,
         'selected_prompt_batch':selected['prompt_batch'],'selected':selected}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_SELECT
  PROMPT_BATCH="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_prompt_batch"])' "$SCREEN/summary.json")"
fi
echo "selected_prompt_batch=$PROMPT_BATCH" >>"$RUN_ROOT/manifest.txt"

if ! test -f "$RUN_ROOT/summary.json"; then
  "$PY" -u scripts/analyze_drm_inpainting_guided_exploration.py \
    --source-config "$SOURCE_CONFIG" --load-checkpoint "$SOURCE" \
    --expected-checkpoint-sha256 "$SOURCE_SHA" --data-path "$DATA" \
    --output-dir "$RUN_ROOT" --prompts 94 \
    --prompt-group-quotas arc15_hard100=47,arc2_full120=47 \
    --max-prompts-per-task 3 --prompt-batch-size "$PROMPT_BATCH" \
    --group-size 4 --hint-fractions 0.05,0.10,0.20,0.40 \
    --hint-boundary-fractions 0.25,0.50,0.75 --seed 826111
fi

"$PY" - "$RUN_ROOT/summary.json" <<'PY_VALIDATE'
import json,math,sys
x=json.load(open(sys.argv[1]))
assert x['status']=='complete' and x['model_updates']==0
assert x['query_labels_loaded'] is False
assert x['selection_scope']=='held_out_official_support_reconstruction_only'
assert x['selected_prompt_groups']=={'arc15_hard100':47,'arc2_full120':47}
assert x['prompts']==94 and x['group_size']==4 and len(x['arms'])==6
assert [a['name'] for a in x['arms'][:2]]==[
    'ordinary_base','ordinary_extra_compute_control']
assert [a['hint_fraction'] for a in x['arms'][2:]]==[0.05,0.1,0.2,0.4]
for arm in x['arms']:
    assert arm['metrics']['groups']==94
    assert arm['metrics']['trajectories']==376
    for value in arm['metrics'].values():
        if isinstance(value,float): assert math.isfinite(value)
print(json.dumps(x['selected'],indent=2,sort_keys=True))
PY_VALIDATE

touch "$RUN_ROOT/IGPO_DIAGNOSTIC_COMPLETE"
echo "[$(date -Is)] IGPO support diagnostic complete"
