#!/bin/bash
# On-policy trace collection for rejection-sampling fine-tuning: 27B NVFP4 xhigh uncapped, 1 attempt, ARC-AGI-2
# training tasks smallest-first, traces + top-5 logprob summaries saved. Runs in the idle overnight slot (ARC-3 has no
# GH200 plans for tonight); stops itself if an "ARC-3: CLAIMS GPU" line appears in GH200_SCHEDULE.md.
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=rft_traces_arc2train_xhigh_a1_gh200_20261005; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--challenges \$D/challenges.json#--challenges $D/arc2_training_challenges.json#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 1 --seed-base 20261205 --top-logprobs 5 --save-traces/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 46800/" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "arc2_training_challenges.json" $D/run_$NAME.sh && grep -q "save-traces" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (overnight, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU' and it stops within 5 min; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME" ; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
