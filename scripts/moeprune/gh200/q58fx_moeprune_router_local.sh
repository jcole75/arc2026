#!/bin/bash
# moeprune J4c (2026-10-20 19:40): layer-local-only router fitting (train_router.py --local-mode teacher_inputs
# --kd-weight 0) on uniform REAP 50 %, head to head with the end-to-end run (q58f): the ARC-3 Flash-Next design
# (no backprop through the stack). lr 2e-5 (= end-to-end) and 1e-4. ~20 min each. Results go to router_kd/, so J5
# evaluates them too.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; OUT=$MP/runs/router_kd_20261020; M=$C/masks/uniform_reap_0.5.json
[ -s $C/DONE ] && [ -s $M ] || { echo "J2 not done"; exit 1; }
sched "START moeprune router_local_20261020 (layer-local router fitting vs end-to-end, 2 lrs, ~40 min, preemptible)"
rc=0
for LR in 2e-5 1e-4; do
  D=$OUT/uniform_reap_0.5_local$LR; mkdir -p $D; [ -s $D/routers.safetensors ] && continue
  hfjob router_local $D/train.log /src/moeprune/train_router.py --model $BASE --capture $C --mask $M \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr $LR --warmup 10 --kd-weight 0 --local-mode teacher_inputs; rc=$?
  [ $rc -eq 0 ] || break
done
sched "FINISH moeprune router_local_20261020 rc=$rc"
