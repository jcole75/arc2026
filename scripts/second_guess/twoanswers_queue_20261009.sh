#!/bin/bash
# Two hypotheses up front (PTTS-style; intel_20261009.md): eval120, attempt 1, chain mode, --two-answers, same server
# and settings as the chain3 run (vLLM 0.29, prefix caching on, uncapped xhigh, model sampling). Compare with chain3
# (64/172 attempt 1, 9.29M tokens) + second-guess follow-up (+10 new, 1.30M tokens).
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a1_chain3_twoanswers_eval120_gh200_20261009; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
while pgrep -f "memhole_queue3_20261009.sh" >/dev/null; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008#$NAME#g" \
    -e "s/--attempts 1 --chain-tests --save-traces/--attempts 1 --chain-tests --two-answers --save-traces/" \
    $D/run_direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008.sh > $D/run_$NAME.sh
grep -q -- "--two-answers" $D/run_$NAME.sh && grep -q "$NAME" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4-5 h, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU'; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME" ; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
