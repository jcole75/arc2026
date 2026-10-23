#!/bin/bash
# Shared settings of the ARC-3 router-KD GH200 jobs (research/router_kd_pilot_runbook.md).  Source it; never touches ARC-2 paths/containers.
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md
LOCK=/home/ubuntu/gh200_gpu.lock
A=/lambda/nfs/east-3/arc3/router-kd                                     # data, teacher cache, runs (ARC-3 NFS tree)
SRC=/home/ubuntu/arc3-staged/router-kd                                  # staged repo subset (read-only in the container)
NV_NVFP4=/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c   # NVFP4 export's BF16 dense tensors (PLE n-gram shards differ from Intel)
# Intel's own non-expert tensors (scripts/router_kd/fetch_intel_dense.py) once fetched: what we serve; the NVFP4 copy only as a fallback
if [ -f $A/intel-dense/model.safetensors.index.json ]; then NV=$A/intel-dense; else NV=$NV_NVFP4; fi
EXP=/lambda/nfs/east-3/arc3/intel-w4a16-experts-4c67bf68                # Intel W4A16 experts + routers, per layer (59 GB)
IMG=${IMG:-arc3/routerkd:v1}
NAME=arc3-routerkd                                                      # our container; never memhole*/arcsmith/nvarc
DATA=$A/data/dprime2
TEACHER=$A/teacher-dprime2
M="--config $A/meta --dense /models/nvfp4 --experts $EXP --device cuda"
ct() { TZ=America/Chicago date '+%F %H:%M'; }
sched() { echo "- $(ct) ARC-3: $*" >> $SCHED; }
# dock STEP OUTDIR [--gpu] module args... : one python module in our container, log to OUTDIR/STEP.log
dock() {
  local step=$1 out=$2; shift 2
  local gpu=""
  if [ "${1:-}" = "--gpu" ]; then gpu="--gpus all"; shift; fi
  sudo -n docker rm -f $NAME >/dev/null 2>&1
  sudo -n docker run --rm --name $NAME $gpu --ipc=host --network ${NET:-none} \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e FLA_FLASH_QLA=0 -e PYTHONPATH=/src -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e ROUTER_KD_EXPERT_PATH -e ROUTER_KD_GEMM -e ROUTER_KD_EXPERT_BLOCK \
    -v $SRC:/src:ro -v $A:$A -v $EXP:$EXP:ro -v $NV:/models/nvfp4:ro -w /src --entrypoint python3 $IMG -m "$@" > $out/$step.log 2>&1
  local rc=$?
  echo "$(ct) $step rc=$rc" >> $out/steps.txt
  return $rc
}
gpu_idle() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
# END_CT is "HH:MM" (today) or any date(1) string in CT, e.g. "tomorrow 21:40" (10-23: a block across midnight)
mins_until() { local d="$1"; [[ "$d" =~ ^[0-9]{1,2}:[0-9]{2}$ ]] && d="today $d"; echo $(( ( $(TZ=America/Chicago date -d "$d" +%s) - $(date +%s) ) / 60 )); }
