#!/bin/bash
# moeprune (2026-10-21 22:10): end-to-end router KD with fp32 masters on the search 50 % mask at the lr picked by the
# uniform-REAP sweep (q58hz), + its evalcand arm (FP8, seed 3, paired with J5). ~45 min. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; EV=$MP/runs/eval_20261020; MK=search_reap_0.5
LR=$(sed -n 's/^best lr //p' $K/lr_sweep_fp32.log 2>/dev/null | tail -1); LR=${LR:-2e-5}
sched "START moeprune router_fp32_search_20261022 (fp32-master router KD on the search mask at lr $LR + accuracy arm, ~45 min, preemptible)"
D=$K/${MK}_fp32; mkdir -p $D; rc=0
if [ ! -s $D/routers.safetensors ]; then
  hfjob router_fp32s $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $C/masks/$MK.json \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr $LR --warmup 10; rc=$?
fi
AO=$EV/kd_${MK}_fp32
if [ $rc -eq 0 ] && [ ! -s $AO/DONE ] && ! claimed; then
  mkdir -p $AO; export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
  if serve $FP8 q36 $AO -e ARC_MOE_MASK=$D/mask.json -e ARC_MOE_ROUTER=$D/routers.safetensors; then
    echo "lr $LR" > $AO/LR; gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; rc=$?; stop_server $AO; [ $rc -eq 0 ] && echo ok > $AO/DONE
  else rc=1; fi
fi
sched "FINISH moeprune router_fp32_search_20261022 rc=$rc"
