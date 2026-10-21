#!/bin/bash
# moeprune (2026-10-21 16:50): student-trajectory layer-local router fitting (train_router.py --local-mode student_inputs
# --kd-weight 0) on the REAP uniform 50 % mask. No gradient through the stack (feasible on Flash-Next from captures of the
# pruned model), unlike end-to-end KD; unlike ARC-3's teacher-trajectory fit (which did not help on Flash-Next, 10-21) it
# fits each router on the input the pruned stack produces. lr 2e-5 and 1e-4; each followed by its evalcand arm (FP8,
# seed 3, paired with J5). ~1 h. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; K=$MP/runs/router_kd_20261020; EV=$MP/runs/eval_20261020; M=$C/masks/uniform_reap_0.5.json
sched "START moeprune router_student_local_20261021 (student-trajectory layer-local router fit + accuracy arms, ~1 h, preemptible)"
rc=0
for LR in 2e-5 1e-4; do
  D=$K/uniform_reap_0.5_slocal$LR; mkdir -p $D
  if [ ! -s $D/routers.safetensors ]; then
    hfjob router_slocal $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $M \
      --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
      --steps 150 --tokens-per-step 32768 --eval-every 25 --lr $LR --warmup 10 --kd-weight 0 --local-mode student_inputs; rc=$?
    [ $rc -eq 0 ] || break
  fi
  AO=$EV/kd_uniform_reap_0.5_slocal$LR; mkdir -p $AO; [ -s $AO/DONE ] && continue; claimed && { rc=75; break; }
  export VLLM_EXTRA="--attention-backend TRITON_ATTN --no-enable-prefix-caching" SEQS=192 CONC=192
  serve $FP8 q36 $AO -e ARC_MOE_MASK=$D/mask.json -e ARC_MOE_ROUTER=$D/routers.safetensors || { rc=1; break; }
  gen $AO/evalcand.jsonl evalcand 1 16384 q36 --seed 3; rc=$?
  stop_server $AO; [ $rc -eq 0 ] && echo ok > $AO/DONE || break
done
sched "FINISH moeprune router_student_local_20261021 rc=$rc"
