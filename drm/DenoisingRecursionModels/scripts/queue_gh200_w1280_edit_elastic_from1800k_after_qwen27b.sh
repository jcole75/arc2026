#!/usr/bin/env bash
set -Eeuo pipefail

BASE=/lambda/nfs/east-3/arc2026-drm
ROOT="$BASE/repo_w1280_edit_elastic_from1800k_20260820"
PY="$BASE/venv/bin/python"
QWEN_RUN="$BASE/qwen35_27b_train/runs/arc2_train_plus_eval90_sft_lora_r32_u64_recovery_20260820"
SOURCE_ROOT="$BASE/checkpoints/drm_w1280_second_epoch_lr6e6_to3e6_from1600k_to3200k_20260817"
SOURCE="$SOURCE_ROOT/step_1800000"
RUN="$BASE/runs/drm_w1280_second_epoch_edit_elastic_from1800k_to3200k_20260820"
CKROOT="$BASE/checkpoints/drm_w1280_second_epoch_edit_elastic_from1800k_to3200k_20260820"
PROBE="$RUN/batch_probe_b128_depth_schedule10"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
CONFIG=cfg_pretrain_support_idfree_w1280_c4_second_epoch_edit_elastic_from1800k
RUN_ID=drm_w1280_second_epoch_edit_elastic_from1800k_to3200k_20260820
PROJECT=arc2026-drm-pretrain-w1280-second-epoch-edit-elastic
START_STEP=1600000
FORK_STEP=1800000
TARGET_STEP=3200000

mkdir -p "$RUN" "$RUN/wandb" "$RUN/torchinductor_cache" "$CKROOT"
exec 8>"$RUN/launcher.lock"
flock -n 8 || { echo "another launcher owns $RUN" >&2; exit 1; }
exec > >(tee -a "$RUN/run.log") 2>&1
trap 'status=$?; printf "%s exit_status=%s\n" "$(date -Is)" "$status" >"$RUN/FAILED"; exit "$status"' ERR

if test -e "$RUN/COMPLETE"; then
  echo "[$(date -Is)] already complete"
  exit 0
fi

touch "$RUN/QUEUED"
(
  cd "$ROOT"
  find . -type f \( \
    -name '*.py' -o -name '*.yaml' -o -name '*.sh' -o \
    -name 'requirements*.txt' -o -name 'UPSTREAM_REVISION' \
    \) -print0 | sort -z | xargs -0 sha256sum
) > "$RUN/runtime_manifest.sha256"

echo "[$(date -Is)] queued behind Qwen rank-32 run: $QWEN_RUN"
while ! test -e "$QWEN_RUN/COMPLETE" && ! test -e "$QWEN_RUN/FAILED"; do
  sleep 30
done
echo "[$(date -Is)] Qwen terminal marker=$(test -e "$QWEN_RUN/COMPLETE" && echo COMPLETE || echo FAILED)"

while :; do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  test -z "$busy" && break
  echo "[$(date -Is)] waiting for GPU process pid(s)=$busy"
  sleep 30
done

cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor_cache"
export WANDB_MODE=online
export WANDB_PROJECT="$PROJECT"
export WANDB_RUN_ID="$RUN_ID"
export WANDB_RESUME=allow
export WANDB_RUN_GROUP="$RUN_ID"
export WANDB_DIR="$RUN/wandb"
source "$BASE/secrets.env" 2>/dev/null || true

test -x "$PY"
test -n "${WANDB_API_KEY:-}"
for path in "$SOURCE" "$SOURCE_ROOT/rm.py" "$SOURCE_ROOT/losses.py" \
  "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
  "$ARCGEN/mixture_manifest.json"; do
  test -s "$path"
done

test "$(sha256sum "$SOURCE" | awk '{print $1}')" = c39af342c241a23947bb8fa5ab9226a6393d9dac226082692965cba11132c93b
test "$(sha256sum "$SOURCE_ROOT/rm.py" | awk '{print $1}')" = a457370eb5c45e266928721b1d02f8d85b06c056dbfd3d1ebfe2a2d32b4476c7
test "$(sha256sum "$SOURCE_ROOT/losses.py" | awk '{print $1}')" = a9e515642e0e398d59f01f0ced744c2486ffd3fc62844ccf671985dc3e157dae

# Preserve the fork's runtime source contract beside every new checkpoint.
cp models/recursive_reasoning/rm.py "$CKROOT/rm.py"
cp models/losses.py "$CKROOT/losses.py"
cp pretrain.py "$CKROOT/pretrain.py"
cp "configs/$CONFIG.yaml" "$CKROOT/all_config.source.yaml"
cp configs/arch/drm_support_w1280_c4_edit_observed_only_elastic_anchored.yaml "$CKROOT/arch.source.yaml"

"$PY" - "$RUN/protocol.json" "$SOURCE" "$ROOT" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out, source, root = map(Path, sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
payload={
  'status':'queued_for_probe','source_checkpoint':str(source),
  'source_sha256':sha(source),'source_step':1800000,'target_step':3200000,
  'architecture_fork':'W1280 fixed C4 -> zero-start observed edit prior plus anchored elastic recurrence',
  'function_preserving_at_fixed_c4':True,
  'elastic_depths':[2,3,4,5,6],
  'elastic_schedule':[4,2,4,3,4,5,4,6,4,4],
  'cycles_per_10_updates':40,
  'new_parameter_count_expected':2,
  'optimizer_state_contract':'retain inherited Adam-Atan2 buffers and append empty state for two zero-start parameters',
  'batch_probe':{'logical_batch':128,'updates':10,'covers_max_depth':6},
  'global_batch_size':128,'data_seed_offset_at_fork':200000,
  'lr_schedule':'original second-epoch cosine, offset 1600000, 6e-6 to 3e-6',
  'data_sampling_weights':[0.8,0.15,0.05],
  'runtime_sha256':{
    'rm.py':sha(root/'models/recursive_reasoning/rm.py'),
    'losses.py':sha(root/'models/losses.py'),
    'pretrain.py':sha(root/'pretrain.py'),
  },
  'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY

# Real ten-update probe at the full logical batch covers the entire anchored
# schedule, including C6. The full continuation always restarts from 1.8M.
if ! test -s "$PROBE/checkpoints/step_1800010"; then
  mkdir -p "$PROBE/checkpoints"
  echo "[$(date -Is)] starting elastic+edit batch-128 ten-update probe"
  set +e
  WANDB_MODE=disabled "$PY" -m torch.distributed.run --nproc-per-node 1 \
    --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py --config-name "$CONFIG" \
    "data_paths=[$NVARC,$MEGA,$ARCGEN]" "data_sampling_weights=[0.80,0.15,0.05]" \
    data_seed_offset=200000 epochs=10 global_batch_size=128 \
    max_steps=1800010 stop_after_steps=1800010 \
    load_checkpoint="$SOURCE" resume_checkpoint_state=true \
    resume_optimizer_allow_appended_params=true \
    checkpoint_path="$PROBE/checkpoints" checkpoint_interval_steps=10 checkpoint_keep=2 \
    save_optimizer_state=true run_name="${RUN_ID}_batch_probe" project_name="$PROJECT" seed=42 \
    lr=6e-6 lr_min_ratio=0.5 lr_warmup_steps=0 \
    lr_schedule_offset_step=1600000 lr_warmup_start_ratio=1.0 weight_decay=0.1 \
    wandb_log_interval_steps=1 2>&1 | tee "$PROBE/probe.log"
  probe_status=${PIPESTATUS[0]}
  set -e
  if (( probe_status != 0 )); then
    echo "batch-128 probe failed status=$probe_status; refusing full continuation" >&2
    exit "$probe_status"
  fi
fi
test -s "$PROBE/checkpoints/step_1800010"
grep -Fq 'Extended restored optimizer state with 2 appended zero-start parameter(s).' "$PROBE/probe.log"
touch "$RUN/PROBE_PASSED"
echo "[$(date -Is)] batch-128 full-schedule probe passed"

latest_checkpoint() {
  "$PY" - "$SOURCE" "$CKROOT" <<'PY'
import re,sys,torch
from pathlib import Path
source,root=Path(sys.argv[1]),Path(sys.argv[2]); candidates=[(1800000,source)]
for path in root.glob('step_*'):
    match=re.fullmatch(r'step_(\d+)',path.name)
    if match and 1800000 < int(match.group(1)) <= 3200000:
        candidates.append((int(match.group(1)),path))
for step,path in sorted(candidates,reverse=True):
    try: payload=torch.load(path,map_location='cpu',weights_only=False)
    except Exception: continue
    states=payload.get('optimizer_state_dicts') if isinstance(payload,dict) else None
    if payload.get('step')==step and states and len(states[0].get('state',{})):
        print(path); raise SystemExit
raise SystemExit('no valid optimizer-bearing checkpoint')
PY
}

attempt=1
while (( attempt <= 100 )); do
  load="$(latest_checkpoint)"
  step="${load##*_}"
  (( step < TARGET_STEP )) || break
  data_offset=$((step - START_STEP))
  echo "[$(date -Is)] attempt=$attempt resume=$step target=$TARGET_STEP data_seed_offset=$data_offset"
  set +e
  "$PY" -m torch.distributed.run --nproc-per-node 1 \
    --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py --config-name "$CONFIG" \
    "data_paths=[$NVARC,$MEGA,$ARCGEN]" "data_sampling_weights=[0.80,0.15,0.05]" \
    data_seed_offset="$data_offset" epochs=10 global_batch_size=128 \
    max_steps="$TARGET_STEP" stop_after_steps="$TARGET_STEP" \
    load_checkpoint="$load" resume_checkpoint_state=true \
    resume_optimizer_allow_appended_params=true \
    checkpoint_path="$CKROOT" checkpoint_interval_steps=25000 checkpoint_keep=80 \
    save_optimizer_state=true run_name="$RUN_ID" project_name="$PROJECT" seed=42 \
    lr=6e-6 lr_min_ratio=0.5 lr_warmup_steps=0 \
    lr_schedule_offset_step=1600000 lr_warmup_start_ratio=1.0 weight_decay=0.1
  status=$?
  set -e
  if (( status != 0 )); then
    echo "[$(date -Is)] trainer exited status=$status; resuming latest valid checkpoint"
    attempt=$((attempt+1))
    sleep 60
  fi
done

terminal="$CKROOT/step_$TARGET_STEP"
test -s "$terminal"
sha256sum "$terminal" > "$terminal.sha256"
touch "$RUN/COMPLETE"
echo "[$(date -Is)] complete checkpoint=$terminal"
