#!/bin/bash
# 27B check of the prompt-optimization result (docs/experiments/prompt_opt_20261010.md): the `efficient` paragraph added to
# the Kaggle prompt, chain on, attempt 1, same build/settings as chain3 (64/172 at 9.29M tokens); 36 eval tasks (first 36
# of the promptopt dev split) so it fits before ARC-3's 18:15 CT slot. Hard stop 17:55 CT; preemptible by an ARC-3 claim.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a1_chain3_efficient_eval36_gh200_20261010; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
claimed() { grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; }
STOP=$(TZ=America/Chicago date -d "17:55" +%s)
until grep -q "ARC-2: FINISH feedback replay" $SCHED || ! pgrep -f temp_feedback_queue_20261010.sh >/dev/null; do sleep 60; done
sleep 30
exec 9>/home/ubuntu/gh200_gpu.lock; flock -w 1800 9 || { echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: SKIP $NAME (GPU lock busy)" >> $SCHED; exit 0; }
LEFT=$(( STOP - $(date +%s) ))
if claimed || [ $LEFT -lt 3600 ]; then echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: SKIP $NAME (window too short: ${LEFT}s or ARC-3 claim)" >> $SCHED; exit 0; fi
mkdir -p $OUT
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (27B check of the efficient prompt; hard stop 17:55 CT, frees the GPU before ARC-3's 18:15 slot; preemptible; container direct-gh200)" >> $SCHED
( exec 9>&-  # the watcher must not hold the GPU lock
  while sleep 120; do
    pgrep -f "run_$NAME.sh" >/dev/null || break
    if claimed; then pkill -f "direct_arm.py.*$NAME"; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
  done ) &
sed -e "s#direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008#$NAME#g" \
    -e "s#--challenges /home/ubuntu/arc2026-staged/direct_gh200_20261002/eval120_challenges.json#--challenges $D/eval36_efficient_challenges.json#" \
    -e "s#--template \$D/arcprize_system_prompt.txt#--template \$D/arcprize_system_prompt_efficient.txt#" \
    -e "s#^python3 \$D/direct_arm.py#timeout --signal=INT \$(( $STOP - \$(date +%s) - 120 )) python3 \$D/direct_arm.py#" \
    -e "s#--deadline-seconds 46800#--deadline-seconds 3600#" \
    $D/run_direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008.sh > $D/run_$NAME.sh
grep -q eval36_efficient_challenges $D/run_$NAME.sh && grep -q arcprize_system_prompt_efficient $D/run_$NAME.sh && grep -q "^timeout" $D/run_$NAME.sh \
  && grep -q "deadline-seconds 3600" $D/run_$NAME.sh || { echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (sed)" >> $SCHED; exit 1; }
bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME (GPU free)" >> $SCHED
