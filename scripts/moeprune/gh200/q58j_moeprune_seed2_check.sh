#!/bin/bash
# moeprune (2026-10-21 02:50): second-seed check (seed 4) of the headline J5 result: base vs REAP uniform 50 % mask-only
# vs + end-to-end router KD (+ the search-mask KD model if trained). FP8, same settings as J5. ~1.3 h. Resumable per arm.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; OUT=$MP/runs/eval_seed4_20261021; mkdir -p $OUT
sched "START moeprune eval_seed4_20261021 (seed-4 repeat of base / mask / router-KD arms, ~1.3 h, preemptible)"
export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
arm() { local AN=$1; shift; local AO=$OUT/$AN; mkdir -p $AO; [ -s $AO/DONE ] && return 0; claimed && return 75
  serve $FP8 q36 $AO "$@" || return 1
  gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 4; local r=$?; stop_server $AO; [ $r -eq 0 ] && echo ok > $AO/DONE; return $r; }
rc=0
arm base || rc=$?
[ $rc -eq 0 ] && { arm kd_uniform_reap_0.5 -e ARC_MOE_MASK=$K/uniform_reap_0.5/mask.json -e ARC_MOE_ROUTER=$K/uniform_reap_0.5/routers.safetensors || rc=$?; }
[ $rc -eq 0 ] && { arm mask_uniform_reap_0.5 -e ARC_MOE_MASK=$C/masks/uniform_reap_0.5.json || rc=$?; }
[ $rc -eq 0 ] && [ -s $K/search_reap_0.5/routers.safetensors ] && { arm kd_search_reap_0.5 -e ARC_MOE_MASK=$K/search_reap_0.5/mask.json -e ARC_MOE_ROUTER=$K/search_reap_0.5/routers.safetensors || rc=$?; }
[ $rc -eq 0 ] && [ -s $K/uniform_reap_0.5_fp32/routers.safetensors ] && { arm kd_uniform_reap_0.5_fp32 -e ARC_MOE_MASK=$K/uniform_reap_0.5_fp32/mask.json -e ARC_MOE_ROUTER=$K/uniform_reap_0.5_fp32/routers.safetensors || rc=$?; }
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune eval_seed4_20261021 rc=$rc"
