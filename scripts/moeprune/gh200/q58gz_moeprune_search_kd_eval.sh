#!/bin/bash
# moeprune J5b (2026-10-20 20:55): router KD (end-to-end, lr 2e-5, 150 steps) on the combined-KL search mask at 50 %
# (held KL 0.0076 vs uniform REAP 0.0089), then its evalcand accuracy arm (FP8, seed 3) in the J5 eval dir, so the RL
# setup picker can choose it. ~45 min. Preemptible/resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; M=$C/masks/search_reap_0.5.json; D=$MP/runs/router_kd_20261020/search_reap_0.5
EV=$MP/runs/eval_20261020; [ -s $M ] || { echo "no search mask"; exit 1; }
sched "START moeprune search_kd_eval_20261020 (router KD on the 50 % search mask + its accuracy arm, ~45 min, preemptible)"
mkdir -p $D; rc=0
if [ ! -s $D/routers.safetensors ]; then
  hfjob search_kd $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $M \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr 2e-5 --warmup 10; rc=$?
fi
if [ $rc -eq 0 ]; then
  export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
  for AN in kd_search_reap_0.5 mask_search_reap_0.5; do
    AO=$EV/$AN; mkdir -p $AO; [ -s $AO/DONE ] && continue; claimed && { rc=75; break; }
    if [ $AN = kd_search_reap_0.5 ]; then X="-e ARC_MOE_MASK=$D/mask.json -e ARC_MOE_ROUTER=$D/routers.safetensors"; else X="-e ARC_MOE_MASK=$M"; fi
    serve $FP8 q36 $AO $X || { rc=1; break; }
    gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; rc=$?
    stop_server $AO; [ $rc -eq 0 ] && echo ok > $AO/DONE || break
  done
fi
sched "FINISH moeprune search_kd_eval_20261020 rc=$rc"
