#!/bin/bash
# moeprune (2026-10-20 19:25): super-expert check (super_experts.py) - flag experts with extreme output peaks and list
# which capture masks drop any of them. 40 calib traces, ~5 min.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
C=$MP/runs/capture_20261020; [ -s $C/DONE ] || { echo "J2 not done"; exit 1; }
sched "START moeprune super_experts_20261020 (super-expert outlier check, ~5 min)"
hfjob super_experts $C/super_experts.log /src/moeprune/super_experts.py --model $BASE --capture $C \
  --traces $MP/runs/base_gen_20261020/calib.jsonl --challenges $PANELS/calib_challenges.json; rc=$?
sched "FINISH moeprune super_experts_20261020 rc=$rc"
