#!/bin/bash
# moeprune J5 (2026-10-20): accuracy of the capture masks (uniform at 25/50 %, non-uniform at every fraction) and of
# the router-recovered models (J4) on evalcand (1 sample, seed 3, 16k cap) in vLLM via the
# router-mask patch, plus memory-hole baselines of the unpruned model (R-SWA prompt + last W generated tokens,
# W = 1024 / 2048 / 4096) and an unpruned control on the same seed. ~2.5 h. Resumable per arm.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
CAP=$MP/runs/capture_20261020; [ -s $CAP/DONE ] || { echo "J2 not done"; exit 1; }
KD=$MP/runs/router_kd_20261020
NAME=eval_20261020; OUT=$MP/runs/$NAME; mkdir -p $OUT
export SEQS=192 CONC=192
sched "START moeprune $NAME (vLLM accuracy of prune masks + memory-hole baselines on evalcand, ~2.5 h, preemptible)"
# served FP8 (no weight sync here); the RL jobs J6/J7 are bf16 and carry their own baselines
for W in 1024 2048 4096; do [ -d $MP/models/q36fp8-rswa$W ] || python3 $SRC/lab/make_rswa_variant.py $W --base $FP8 --dst $MP/models/q36fp8-rswa$W; done
# same backend for every arm (R-SWA needs Triton attention); no prefix caching anywhere
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching"
arm() {  # arm NAME MODEL_DIR [docker -e args]
  local AN=$1 MD=$2; shift 2; local AO=$OUT/$AN; mkdir -p $AO
  [ -s $AO/DONE ] && return 0; claimed && return 75
  serve $MD q36 $AO "$@" || { echo "serve fail $AN" >> $OUT/arms.log; return 1; }
  gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; local r=$?
  stop_server $AO; [ $r -eq 0 ] && echo ok > $AO/DONE; echo "$AN rc=$r" >> $OUT/arms.log; return $r
}
arm base $FP8
arm base_rswa1024 $MP/models/q36fp8-rswa1024 -e ARC_RSWA_HEAD=0
arm base_rswa2048 $MP/models/q36fp8-rswa2048 -e ARC_RSWA_HEAD=0
arm base_rswa4096 $MP/models/q36fp8-rswa4096 -e ARC_RSWA_HEAD=0
for D in $(ls -d $KD/*/ 2>/dev/null); do M=$(basename $D); [ -s $D/routers.safetensors ] || continue
  arm kd_$M $FP8 -e ARC_MOE_MASK=$D/mask.json -e ARC_MOE_ROUTER=$D/routers.safetensors || [ $? -ne 75 ] || break; done
for M in $(ls $CAP/masks/ | grep -v -E "^uniform_.*_(0.375|0.625).json|^nonuni_reap_0.25|^uniform_count_0.25" | sort); do arm mask_${M%.json} $FP8 -e ARC_MOE_MASK=$CAP/masks/$M || [ $? -ne 75 ] || break; done
claimed && rc=75 || { echo ok > $OUT/DONE; rc=0; }
sched "FINISH moeprune $NAME rc=$rc"
