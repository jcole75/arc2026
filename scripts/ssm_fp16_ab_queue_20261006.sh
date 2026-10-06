#!/bin/bash
# A/B for the Kaggle notebook's --mamba-ssm-cache-dtype float16: holdout30, NVFP4 27B, xhigh uncapped, 2 attempts, c16,
# default seeds (same as the fp32 run direct_xhigh_uncapped_a2_gh200_20261004: 24/50, 8.54M tokens). Model config default
# is mamba_ssm_dtype float32. Runs after the overnight trace collection; preemptible by an ARC-3 claim line.
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
until grep -q "FINISH rft_traces_arc2train\|STOPPED rft_traces_arc2train" $SCHED; do sleep 60; done
NAME=direct_xhigh_uncapped_a2_ssmfp16_gh200_20261006; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--quantization compressed-tensors#--quantization compressed-tensors --mamba-ssm-cache-dtype float16#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 2/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 30000/" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "mamba-ssm-cache-dtype float16" $D/run_$NAME.sh && grep -q "max-tokens 245760" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4 h, preemptible by an 'ARC-3: CLAIMS GPU' line; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME"; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
