#!/bin/bash
# moeprune J4 (2026-10-20): router recovery (train_router.py) for the 50 % masks from J2: non-uniform (best criterion)
# and uniform (best criterion). 150 steps x 32k tokens each, KD to recorded teacher top-64 + local MoE reconstruction.
# ~1-1.5 h per mask. Preemptible; a mask is skipped once its routers.safetensors exists.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
CAP=$MP/runs/capture_20261020; [ -s $CAP/DONE ] || { echo "J2 not done"; exit 1; }
NAME=router_kd_20261020; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (HF router distillation for 50 % masks, ~2.5 h, preemptible; container memhole-moeprune-hf)"
rc=0
for M in $(ls $CAP/masks/ | grep -E "^(nonuni|uniform)_" | grep "_0.5.json" | grep -v "^uniform_count_" | sort -r); do
  D=$OUT/${M%.json}; mkdir -p $D; [ -s $D/routers.safetensors ] && continue
  hfjob $NAME $D/train.log /src/moeprune/train_router.py --model $BASE --capture $CAP --mask $CAP/masks/$M \
    --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --out $D \
    --steps 150 --tokens-per-step 32768 --eval-every 25 --lr 2e-5 --warmup 10; rc=$?
  [ $rc -eq 0 ] || break
done
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune $NAME rc=$rc"
