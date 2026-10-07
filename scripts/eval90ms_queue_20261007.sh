#!/bin/bash
# eval90 baseline under Kaggle sampling (model generation_config: top-k 20, top-p 0.95), xhigh uncapped x2, fp32 state.
# Reference for all further A/Bs on the 120-task panel (with the holdout30 modelsampling arm).
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--challenges \$D/challenges.json#--challenges $D/eval90_challenges.json#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 2 --save-traces/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 46800/" -e "s/ --generation-config vllm//" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "eval90_challenges.json" $D/run_$NAME.sh && ! grep -q -- "--generation-config vllm" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~7 h, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU' and it stops within 5 min; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME" ; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
