#!/bin/bash
# Shared helpers for the moeprune GH200 jobs (2026-10-20). Source from a queue job.
# vLLM 0.30 server for Qwen3.6-35B-A3B bf16 with the R-SWA patch stack (inert unless the config has rswa_window) and the
# expert-mask patch (inert unless ARC_MOE_MASK / ARC_MOE_ROUTER are set).
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
MP=$A/moeprune                         # data + runs root
SRC=/home/ubuntu/arc2026-staged/moeprune   # staged scripts (repo scripts/moeprune + deps)
BASE=$A/models/Qwen3.6-35B-A3B
# FP8 (official block-e4m3, routers kept bf16) for jobs without RL weight sync: ~3x the KV pool of bf16 on the GH200
FP8=$A/models/Qwen3.6-35B-A3B-FP8
PANELS=$MP/panels
PORT=18100
# MTP-2 speculative decoding (lossless); the drafter is never pruned or RL-updated, only its acceptance changes
SPEC="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'"
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
sched() { echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: $*" >> $SCHED; }

# serve MODEL_DIR NAME OUTDIR [extra docker -e args...]; returns 0 when healthy
serve() {
  local MD=$1 NAME=$2 OUT=$3; shift 3
  sudo -n docker rm -f memhole-moeprune >/dev/null 2>&1
  sudo -n docker run -d --name memhole-moeprune --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 "$@" \
    -v $SRC:/src -v /lambda/nfs/east-3:/lambda/nfs/east-3 \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /src/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /src/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /src/moeprune/patch_vllm030_moemask.py --site /usr/local/lib/python3.12/dist-packages && \
    exec vllm serve $MD --served-model-name $NAME --host 127.0.0.1 --port $PORT --max-model-len ${MAXLEN:-24576} \
    --gpu-memory-utilization ${GPU_UTIL:-0.92} --max-num-seqs ${SEQS:-128} --max-num-batched-tokens 16384 \
    --reasoning-parser qwen3 --language-model-only --mamba-ssm-cache-dtype float32 ${VLLM_EXTRA:-} ${SPEC:-}" > $OUT/docker_run.out 2>&1
  local T0=$(date +%s)
  until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 1800 ] || ! sudo -n docker ps -q -f name=memhole-moeprune | grep -q .; then
      sudo -n docker logs memhole-moeprune > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole-moeprune >/dev/null 2>&1; return 1; fi
  done
  sudo -n docker logs memhole-moeprune 2>&1 | grep -E "ARC|KV cache|applied" > $OUT/server_start.txt
  return 0
}
stop_server() { sudo -n docker logs memhole-moeprune > ${1:-/dev/null}/server.log 2>&1; sudo -n docker rm -f memhole-moeprune >/dev/null 2>&1; }

# gen OUTFILE PANEL SAMPLES MAXTOK NAME [extra args]; stops early on an ARC-3 claim (resumable)
gen() {
  local OUTF=$1 PANEL=$2 NS=$3 MT=$4 NAME=$5; shift 5
  python3 $SRC/moeprune/gen_client.py --challenges $PANELS/${PANEL}_challenges.json --solutions $PANELS/${PANEL}_solutions.json \
    --out $OUTF --base-url http://127.0.0.1:$PORT --model $NAME --samples $NS --max-tokens $MT --concurrency ${CONC:-128} "$@" \
    >> ${OUTF%.jsonl}.log 2>&1 & local CP=$!
  while kill -0 $CP 2>/dev/null; do
    if claimed; then kill $CP; echo "stopped for ARC-3 claim" >> ${OUTF%.jsonl}.log; return 75; fi
    sleep 30
  done
  wait $CP
}

# hfjob NAME LOGFILE python-args... : run a moeprune HF script in the training image (GPU), preemptible on ARC-3 claim
hfjob() {
  local N=$1 LOGF=$2; shift 2
  sudo -n docker rm -f memhole-moeprune-hf >/dev/null 2>&1
  sudo -n docker run -d --name memhole-moeprune-hf --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${HFJOB_ENV:-} -v $SRC:/src -v /lambda/nfs/east-3:/lambda/nfs/east-3 \
    --entrypoint python3 arc/moeprune-train:v1 "$@" > /dev/null
  while sudo -n docker ps -q -f name=memhole-moeprune-hf | grep -q .; do
    if claimed; then sudo -n docker logs memhole-moeprune-hf > $LOGF 2>&1; sudo -n docker rm -f memhole-moeprune-hf >/dev/null; return 75; fi
    sleep 30
  done
  sudo -n docker logs memhole-moeprune-hf > $LOGF 2>&1
  local rc=$(sudo -n docker inspect -f '{{.State.ExitCode}}' memhole-moeprune-hf); sudo -n docker rm -f memhole-moeprune-hf >/dev/null
  return $rc
}
