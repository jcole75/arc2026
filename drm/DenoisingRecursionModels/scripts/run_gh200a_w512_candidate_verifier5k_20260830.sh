#!/usr/bin/env bash
set -Eeuo pipefail

BUNDLE="${DRM_BUNDLE:-/home/ubuntu/arc2026-staged/w512-conjoint-verifier5k-v2-20260830}"
ROOT="$BUNDLE/drm"
PY="${DRM_PYTHON:-/lambda/nfs/east-3/arc2026-drm/venv/bin/python}"
SOURCE="$BUNDLE/source/step_20000"
SOURCE_SHA=64c547518207382500d4dde2ff4e3bc347596c44906b2a594d1b551872cfdb87
RUN_ROOT="${DRM_RUN_ROOT:-/home/ubuntu/arc2026/eval_out/w512_conjoint_verifier5k_v2_gh200a_20260830}"
TRAIN_SEED="${DRM_TRAIN_SEED:-42}"
TRAIN_STEPS="${DRM_TRAIN_STEPS:-5000}"
CHECKPOINTS="$RUN_ROOT/checkpoints"
INITIAL="$RUN_ROOT/initial"
NVARC=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_nvarc_v2_all_seed42
MEGA=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_arc_mega_8m_seed1039
ARCGEN=/lambda/nfs/east-3/arc2026-drm/data/drm_pool_arc_gen_v2_all_seed2036
CONFIG=cfg_pretrain_support_idfree_w512_c4_candidate_conditioned_input_denoising_pilot

[[ "$TRAIN_SEED" =~ ^[0-9]+$ ]]
[[ "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ ]]

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
fail() {
  printf 'failed_at=%s\nmessage=%s\n' "$(date -Is)" "$*" >"$RUN_ROOT/FAILED"
  exit 1
}
trap 'rc=$?; if (( rc != 0 )); then mkdir -p "$RUN_ROOT"; printf "failed_at=%s\nrc=%s\n" "$(date -Is)" "$rc" >"$RUN_ROOT/FAILED"; fi' EXIT

[[ "$(id -un)" == ubuntu ]]
[[ -s "$BUNDLE/SHA256SUMS" && -s "$SOURCE" ]]
(cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS)
echo "$SOURCE_SHA  $SOURCE" | sha256sum -c --quiet
for path in "$PY" "$NVARC/mixture_manifest.json" "$MEGA/mixture_manifest.json" "$ARCGEN/mixture_manifest.json"; do
  [[ -s "$path" ]] || fail "missing required artifact: $path"
done
[[ ! -e "$RUN_ROOT/TRAINING_COMPLETE" ]]
mkdir -p "$RUN_ROOT" "$CHECKPOINTS" "$INITIAL" "$RUN_ROOT/wandb"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=disabled
export WANDB_DIR="$RUN_ROOT/wandb"
export DRM_TRAIN_METRICS_JSONL="$RUN_ROOT/train_metrics.jsonl"

"$PY" -m pytest -q tests/test_input_denoising_adapter.py \
  tests/test_candidate_input_verifier_eval.py
"$PY" -m py_compile pretrain.py models/input_denoising_adapter.py \
  models/recursive_reasoning/rm.py models/losses.py
"$PY" pretrain.py --cfg job --config-name "$CONFIG" >"$RUN_ROOT/resolved_config.yaml"
"$PY" - "$RUN_ROOT/plan.json" "$SOURCE" "$ROOT" "$NVARC" "$MEGA" "$ARCGEN" "$TRAIN_SEED" "$TRAIN_STEPS" <<'PY_PLAN'
import hashlib,json,sys,time
from pathlib import Path
out,source,root=map(Path,sys.argv[1:4])
data=list(map(Path,sys.argv[4:7]))
seed=int(sys.argv[7]); steps=int(sys.argv[8])
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
files=[
 root/'pretrain.py', root/'models/input_denoising_adapter.py',
 root/'models/recursive_reasoning/rm.py', root/'models/losses.py',
 root/'configs/arch/drm_support_w512_c4_candidate_conditioned_input_denoising.yaml',
 root/'configs/cfg_pretrain_support_idfree_w512_c4_candidate_conditioned_input_denoising_pilot.yaml',
 root/'tests/test_input_denoising_adapter.py',
]
payload={
 'format_version':1,
 'protocol':'w512-c4-conjoint-input-output-candidate-verifier-only-v2',
 'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
 'source_checkpoint':str(source),'source_checkpoint_sha256':sha(source),
 'trainable_parameter_fragments':['input_denoiser'],
 'generator_and_support_frozen':True,'resume_checkpoint_state':False,
 'steps':steps,'global_batch_size':128,'examples':steps*128,
 'optimizer':'adam_atan2','lr':3e-4,'warmup_steps':250,'weight_decay':0.01,
 'mask_rates':[0.25,0.5,0.75,1.0],'clean_probability':0.10,
 'training_objective':'independently corrupt and reconstruct both gold training input and output boards through one shared adapter',
 'candidate_negative':'same-canvas previous-row when shape-identical else palette-cycle',
 'candidate_contrastive_weight':0.03,'candidate_contrastive_margin':0.25,
 'data_sampling_weights':[0.80,0.15,0.05],
 'data_sampling_weight_unit':'example','seed':seed,
 'test_query_labels_used':False,
 'artifact_sha256':{str(path):sha(path) for path in files},
 'data_manifest_sha256':{str(path/'mixture_manifest.json'):sha(path/'mixture_manifest.json') for path in data},
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_PLAN

if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
  fail "GPU already has a compute owner at verifier launch"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader >"$RUN_ROOT/gpu_start.txt"
touch "$RUN_ROOT/TRAINING_STARTED"

common=(
  --config-name "$CONFIG"
  "data_paths=[$NVARC,$MEGA,$ARCGEN]"
  '+data_sampling_weights=[0.80,0.15,0.05]'
  +data_sampling_weight_unit=example
  global_batch_size=128
  load_checkpoint="$SOURCE"
  resume_checkpoint_state=false
  project_name=null
  seed="$TRAIN_SEED"
)

# Freeze a deterministic step-zero reference so the terminal audit can prove
# that the verifier changed while every inherited source tensor did not.
if [[ ! -s "$INITIAL/step_0" ]]; then
  env DRM_TRAIN_METRICS_JSONL= "$PY" -m torch.distributed.run \
    --nproc-per-node 1 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
    pretrain.py "${common[@]}" max_steps=0 stop_after_steps=0 \
    checkpoint_path="$INITIAL" checkpoint_interval_steps=1 checkpoint_keep=1 \
    run_name=w512_conjoint_verifier_initial_v2_20260830
fi

say "starting ${TRAIN_STEPS}-step candidate-conditioned conjoint input/output reconstruction training (seed ${TRAIN_SEED})"
set +e
"$PY" -m torch.distributed.run \
  --nproc-per-node 1 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 --nnodes=1 \
  pretrain.py "${common[@]}" max_steps="$TRAIN_STEPS" stop_after_steps="$TRAIN_STEPS" \
  checkpoint_path="$CHECKPOINTS" checkpoint_interval_steps=1000 checkpoint_keep=6 \
  run_name="w512_conjoint_verifier_seed${TRAIN_SEED}_steps${TRAIN_STEPS}_gh200a_20260830" \
  2>&1 | tee "$RUN_ROOT/run.log"
train_rc=${PIPESTATUS[0]}
set -e
(( train_rc == 0 )) || fail "training exited rc=$train_rc"
[[ -s "$CHECKPOINTS/step_$TRAIN_STEPS" && -s "$INITIAL/step_0" ]] || fail "terminal checkpoint missing"
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader >"$RUN_ROOT/gpu_terminal.txt"

"$PY" - "$SOURCE" "$INITIAL/step_0" "$CHECKPOINTS/step_$TRAIN_STEPS" "$RUN_ROOT/checkpoint_audit.json" "$TRAIN_STEPS" <<'PY_AUDIT'
import hashlib,json,sys,time,torch
from pathlib import Path
source_path,initial_path,final_path,out=map(Path,sys.argv[1:5]); expected_step=int(sys.argv[5])
def load(path):
    x=torch.load(path,map_location='cpu',weights_only=False)
    return x, x.get('model_state_dict',x)
def canonical(key):
    for prefix in ('_orig_mod.model.','model.','_orig_mod.'):
        if key.startswith(prefix): return key[len(prefix):]
    return key
def canon(sd):
    result={}
    for key,value in sd.items():
        name=canonical(key)
        if name in result: raise AssertionError(f'duplicate canonical key {name}')
        result[name]=value
    return result
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
source_payload,source=load(source_path)
initial_payload,initial=load(initial_path)
final_payload,final=load(final_path)
source,initial,final=map(canon,(source,initial,final))
assert source_payload.get('step')==20000
assert initial_payload.get('step')==0
assert final_payload.get('step')==expected_step
unchanged=[]
for key,value in source.items():
    assert key in final,(key,'missing terminal source tensor')
    assert torch.equal(value,final[key]),(key,'source tensor changed')
    unchanged.append(key)
adapter_keys=sorted(key for key in final if 'input_denoiser.' in key)
assert adapter_keys and set(adapter_keys)=={key for key in initial if 'input_denoiser.' in key}
changed=[key for key in adapter_keys if not torch.equal(initial[key],final[key])]
assert changed,'verifier tensors did not update'
payload={
 'status':'pass','audited_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
 'source_checkpoint_sha256':sha(source_path),
 'initial_checkpoint_sha256':sha(initial_path),
 'final_checkpoint_sha256':sha(final_path),
 'source_step':20000,'fresh_stage_step':expected_step,
 'unchanged_source_tensor_count':len(unchanged),
 'adapter_tensor_count':len(adapter_keys),'changed_adapter_tensor_count':len(changed),
 'generator_and_support_bit_identical':True,
 'test_query_labels_used':False,
}
out.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
print(json.dumps(payload,indent=2,sort_keys=True))
PY_AUDIT

touch "$RUN_ROOT/TRAINING_COMPLETE"
(
  cd "$RUN_ROOT"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
touch "$RUN_ROOT/TRAINING_AUDIT_COMPLETE"
trap - EXIT
say "conjoint candidate verifier training complete: $CHECKPOINTS/step_$TRAIN_STEPS"
