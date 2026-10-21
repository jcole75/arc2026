#!/bin/bash
# moeprune J1 (2026-10-20): Qwen3.6-35B-A3B baseline (served FP8 from 10-20 16:45; the first ~200 records are bf16) on the forge panels, full attention, no mask.
#   evalcand x1 sample (screening; was x4, cut 10-20 16:40 for speed), calib x2 samples (teacher traces for routing capture / router KD).
# 16k-token cap, Qwen sampling (T=1.0, top-k 20, top-p 0.95). ~1-1.5 h. Preemptible (resumable records).
source /home/ubuntu/arc2026-staged/moeprune/moeprune/gh200/common.sh
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && exit 75
NAME=base_gen_20261020; OUT=$MP/runs/$NAME; mkdir -p $OUT
export SEQS=192 CONC=192
sched "START moeprune $NAME (Qwen3.6-35B-A3B bf16 baseline on forge panels, ~1.5 h, preemptible; container memhole-moeprune port $PORT)"
serve $FP8 q36 $OUT || { sched "FAIL moeprune $NAME (serve)"; exit 1; }
gen $OUT/evalcand.jsonl evalcand 1 16384 q36 --seed 1; rc=$?
[ $rc -eq 0 ] && { gen $OUT/calib.jsonl calib 2 16384 q36 --seed 2; rc=$?; }
stop_server $OUT
[ $rc -eq 0 ] && echo ok > $OUT/DONE
sched "FINISH moeprune $NAME rc=$rc"
