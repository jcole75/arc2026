#!/bin/bash
# Joint multi-output prompts on holdout30 (one request per task for all test inputs), xhigh uncapped x2, default seeds,
# fp32 SSM state. Compare with per-output runs: unc 10-04 (24/50), seed 5 (21/50), fp16 (20/50). Runs after eval90.
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a2_joint_gh200_20261006; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
until grep -q "FINISH direct_xhigh_uncapped_a2_eval90\|STOPPED direct_xhigh_uncapped_a2_eval90" $SCHED; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--challenges \$D/challenges.json#--challenges $D/challenges.json#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 2 --joint-tests --save-traces/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 46800/" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "joint-tests" $D/run_$NAME.sh && grep -q "save-traces" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4 h, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU' and it stops within 5 min; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME" ; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
