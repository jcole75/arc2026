#!/bin/bash
# moeprune J2b (2026-10-20 18:15): re-allocate the non-uniform masks after subtracting the per-layer re-run noise floor
# (~1e-3 KL even at the smallest drop in J2's sensitivity curves). capture.py reuses stats / criteria / sens, measures
# the floor (no pruning, same layer-by-layer re-run path), rebuilds every mask and its held-out KL. ~15 min.
# Clears capture DONE while it works so J4 cannot train on the uncorrected masks.
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
OUT=$MP/runs/capture_20261020; [ -s $OUT/DONE ] || { echo "J2 not done"; exit 1; }
rm -f $OUT/DONE; mkdir -p $OUT/masks_prefloor; mv $OUT/masks/* $OUT/masks_prefloor/; mv $OUT/masks_kl.json $OUT/masks_kl_prefloor.json; cp $OUT/allocation.json $OUT/allocation_prefloor.json
sched "START moeprune capture_floor_20261020 (noise-floor-corrected non-uniform masks, ~15 min, preemptible)"
hfjob capture_floor $OUT/capture_floor.log /src/moeprune/capture.py --model $BASE --traces $MP/runs/base_gen_20261020/calib.jsonl \
  --challenges $PANELS/calib_challenges.json --out $OUT --max-stats-seqs 600; rc=$?
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune capture_floor_20261020 rc=$rc"
