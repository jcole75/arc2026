#!/bin/bash
# moeprune J4b (2026-10-20 18:50): per-layer expert budgets by hill-climbing on the combined model's KL (search_alloc.py),
# 50 % and 62.5 %, because the additive KL-curve DP tied uniform REAP. ~30 min. Masks land in capture/masks/ so J5
# evaluates them. Preemptible (a finished fraction is skipped on rerun).
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; [ -s $C/DONE ] || { echo "J2 not done"; exit 1; }
sched "START moeprune search_alloc_20261020 (combined-KL search for per-layer expert budgets, ~30 min, preemptible)"
hfjob search_alloc $C/search_alloc.log /src/moeprune/search_alloc.py --model $BASE --capture $C \
  --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json --fractions 0.5,0.625; rc=$?
sched "FINISH moeprune search_alloc_20261020 rc=$rc"
