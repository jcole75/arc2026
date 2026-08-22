#!/usr/bin/env bash
set -euo pipefail

ROOT="${DRM_ROOT:-/lambda/nfs/east-3/arc2026-drm/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$BASE/runs/drm_w2048_step1600k_ttt5k_confidence_rl_replication_20260809/RL_REPLICATION_COMPLETE}"
SOURCE_DIR="$BASE/checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5"
SOURCE_CHECKPOINT="$SOURCE_DIR/step_1600000"
SOURCE_CHECKPOINT_SHA256=760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81
SOURCE_CONFIG_SHA256=c2d331f8a6cece8a9f5c469b422d4cdb27c86d4c1c99fa4ca6aef4141927e62b
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808}"
NVARC="$BASE/data/drm_pool_nvarc_v2_all_seed42"
MEGA="$BASE/data/drm_pool_arc_mega_8m_seed1039"
ARCGEN="$BASE/data/drm_pool_arc_gen_v2_all_seed2036"
START_STEP=1600000
STOP_STEP=1650000
TRAIN_BATCH=64
PROJECT=arc2026-drm-conjoint-denoising

mkdir -p "$RUN_ROOT" "$RUN_ROOT/torchinductor_cache"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$BASE/secrets.env" 2>/dev/null || true

for path in "$SOURCE_CHECKPOINT" "$NVARC/mixture_manifest.json" \
  "$MEGA/mixture_manifest.json" "$ARCGEN/mixture_manifest.json"; do
  test -s "$path" || { echo "missing required artifact: $path" >&2; exit 1; }
done
echo "$SOURCE_CHECKPOINT_SHA256  $SOURCE_CHECKPOINT" | sha256sum -c -
echo "$SOURCE_CONFIG_SHA256  $SOURCE_DIR/all_config.yaml" | sha256sum -c -

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for confidence-RL seed replication"
  sleep 30
done

if ! test -f "$RUN_ROOT/CONJOINT_PREFLIGHT_COMPLETE"; then
  "$PY" -m pytest -q tests/test_input_denoising_adapter.py \
    tests/test_support_context.py
  "$PY" -m py_compile pretrain.py models/input_denoising_adapter.py \
    models/recursive_reasoning/rm.py models/losses.py
  touch "$RUN_ROOT/CONJOINT_PREFLIGHT_COMPLETE"
fi

run_arm() {
  local arm="$1" config="$2"
  local checkpoints="$BASE/checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/$arm"
  local arm_root="$RUN_ROOT/$arm"
  local complete="$arm_root/PRETRAIN_COMPLETE"
  mkdir -p "$checkpoints" "$arm_root/wandb"
  finalize_manifest() {
    "$PY" - "$arm_root/run_manifest.json" "$checkpoints/step_$STOP_STEP" <<'PY_FINALIZE'
import hashlib,json,sys,time
from pathlib import Path
manifest,checkpoint=map(Path,sys.argv[1:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
x=json.loads(manifest.read_text()) if manifest.exists() else {}
x.update({'final_checkpoint':str(checkpoint),
          'final_checkpoint_sha256':sha(checkpoint),
          'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
manifest.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
PY_FINALIZE
  }
  if test -s "$checkpoints/step_$STOP_STEP"; then
    finalize_manifest
    touch "$complete"
    echo "[$(date -Is)] reusing completed pretraining arm=$arm"
    return
  fi

  local load_checkpoint="$SOURCE_CHECKPOINT" resume_step="$START_STEP"
  local candidate candidate_step
  shopt -s nullglob
  for candidate in "$checkpoints"/step_*; do
    candidate_step="${candidate##*_}"
    if [[ "$candidate_step" =~ ^[0-9]+$ ]] \
      && (( candidate_step >= START_STEP && candidate_step < STOP_STEP )) \
      && (( candidate_step > resume_step )); then
      load_checkpoint="$candidate"
      resume_step="$candidate_step"
    fi
  done
  shopt -u nullglob

  "$PY" - "$arm_root/run_manifest.json" "$arm" "$config" \
    "$SOURCE_CHECKPOINT" "$SOURCE_DIR/all_config.yaml" \
    "$load_checkpoint" "$resume_step" \
    "$ROOT/configs/$config.yaml" \
    "$ROOT/models/recursive_reasoning/rm.py" "$ROOT/models/losses.py" \
    "$ROOT/models/input_denoising_adapter.py" \
    "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" \
    "$ARCGEN/mixture_manifest.json" <<'PY_MANIFEST'
import hashlib,json,sys,time
from pathlib import Path
args=sys.argv[1:]
out=Path(args[0]); arm=args[1]; config=args[2]
checkpoint=Path(args[3]); source_config=Path(args[4])
resume_checkpoint=Path(args[5]); resume_step=int(args[6])
(
    experiment_config,rm_py,losses_py,input_adapter_py,nvarc_manifest,
    mega_manifest,arcgen_manifest,
)=map(Path,args[7:])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
payload={'protocol':'matched 50k continuation from width-2048 step 1.6M',
 'arm':arm,'config_name':config,'source_checkpoint':str(checkpoint),
 'source_checkpoint_sha256':sha(checkpoint),'source_config':str(source_config),
 'source_config_sha256':sha(source_config),'start_step':1600000,'stop_step':1650000,
 'resume_checkpoint':str(resume_checkpoint),'resume_step':resume_step,
 'global_batch_size':64,'optimizer':'adam_atan2','lr':3e-5,
 'data_sampling_weights':[0.8,0.15,0.05],
 'data_sampling_weight_unit':'example',
 'realized_examples_per_batch':[51,10,3],
 'realized_example_fractions':[51/64,10/64,3/64],
 'seed':42,
 'dynamic_online_augmentation':{'enabled':True,'dihedral':True,
   'color':True,'translation':True},
 'artifact_sha256':{str(path):sha(path) for path in (
   experiment_config,rm_py,losses_py,input_adapter_py,nvarc_manifest,
   mega_manifest,arcgen_manifest)},
 'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
PY_MANIFEST

  echo "[$(date -Is)] starting 50k pretraining arm=$arm config=$config resume_step=$resume_step"
  env WANDB_MODE=online WANDB_PROJECT="$PROJECT" \
    WANDB_RUN_ID="drm-w2048-conjoint50k-${arm}-exactmix-20260809" WANDB_RESUME=allow \
    WANDB_RUN_GROUP=drm_w2048_step1600k_conjoint_input_output_50k_20260808 \
    WANDB_DIR="$arm_root/wandb" \
    TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/torchinductor_cache/$arm" \
    "$PY" -m torch.distributed.run --nproc-per-node 1 \
      --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
      pretrain.py --config-name "$config" \
      "data_paths=[$NVARC,$MEGA,$ARCGEN]" \
      "data_sampling_weights=[0.80,0.15,0.05]" \
      +data_sampling_weight_unit=example \
      data_seed_offset="$resume_step" global_batch_size="$TRAIN_BATCH" \
      max_steps="$STOP_STEP" stop_after_steps="$STOP_STEP" \
      load_checkpoint="$load_checkpoint" resume_checkpoint_state=true \
      checkpoint_path="$checkpoints" checkpoint_interval_steps=5000 \
      checkpoint_keep=12 save_optimizer_state=true \
      run_name="drm_w2048_step1600k_${arm}_50k_20260808" \
      project_name="$PROJECT" seed=42

  test -s "$checkpoints/step_$STOP_STEP"
  finalize_manifest
  touch "$complete"
  echo "[$(date -Is)] completed 50k pretraining arm=$arm"
}

# Treatment first produces the requested result as early as possible. The
# matched continuation control then quantifies ordinary extra-pretraining gain.
run_arm input_denoising_lite \
  cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_input_denoising_lite
run_arm matched_control \
  cfg_pretrain_support_idfree_w2048_c4_long_lr3e5_halt_detached_edit_elastic_anchored

touch "$RUN_ROOT/CONJOINT_50K_PRETRAIN_COMPLETE"
echo "[$(date -Is)] matched conjoint-input/output 50k pretraining complete"
