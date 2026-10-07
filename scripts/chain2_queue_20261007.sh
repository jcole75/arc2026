#!/bin/bash
# Chained multi-input prompts, rerun: v1 lost 36/40 follow-ups to HTTP 400 (history + max_tokens > context); follow-ups now capped at 131k.
# holdout30, xhigh uncapped x2, default seeds, model sampling, JSON grids. Baseline: the modelsampling arm (same seeds).
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a2_chain2_modelsampling_gh200_20261007; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
until grep -q "FINISH direct_xhigh_uncapped_a2_eval90_modelsampling\|STOPPED direct_xhigh_uncapped_a2_eval90_modelsampling" $SCHED; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--challenges \$D/challenges.json#--challenges $D/challenges.json#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 2 --chain-tests --save-traces/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 46800/" -e "s/ --generation-config vllm//" $D/gh200_direct_run.sh > $D/run_$NAME.sh
! grep -q -- "--generation-config vllm" $D/run_$NAME.sh && grep -q "chain-tests" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4 h, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU' and it stops within 5 min; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME" ; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
