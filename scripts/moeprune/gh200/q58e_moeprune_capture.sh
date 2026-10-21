#!/bin/bash
# moeprune J2 (2026-10-20): routing stats + teacher top-64 recording + criterion comparison + per-layer KL sensitivity
# + uniform / non-uniform masks (capture.py) on the base model's calib traces from J1. HF bf16, ~1.5-2.5 h. Resumable.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
[ -s $MP/runs/base_gen_20261020/DONE ] || { echo "J1 not done"; exit 1; }
NAME=capture_20261020; OUT=$MP/runs/$NAME; mkdir -p $OUT
sched "START moeprune $NAME (HF routing capture + sensitivity + masks, ~2 h, preemptible; container memhole-moeprune-hf)"
hfjob $NAME $OUT/capture.log /src/moeprune/capture.py --model $BASE --traces $MP/runs/base_gen_20261020/calib.jsonl \
  --challenges $PANELS/calib_challenges.json --out $OUT --max-stats-seqs 600; rc=$?
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune $NAME rc=$rc"
