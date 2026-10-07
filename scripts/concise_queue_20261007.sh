#!/bin/bash
# OPSDC premise test: does a qualitative conciseness instruction ("Solve concisely, avoid unnecessary steps.") shorten the
# 27B's xhigh traces without losing accuracy? All 120 public eval tasks (holdout30 + eval90), xhigh uncapped x1 (compare attempt 1), default
# seeds, model sampling, fp32 state. Baselines: modelsampling (holdout30) + eval90_modelsampling arms. Runs after chain2.
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
NAME=direct_xhigh_uncapped_a2_concise_eval120_modelsampling_gh200_20261007; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
until grep -q "FINISH direct_xhigh_uncapped_a2_chain2_modelsampling\|STOPPED direct_xhigh_uncapped_a2_chain2_modelsampling" $SCHED; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s#--challenges \$D/challenges.json#--challenges $D/eval120_challenges.json#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 1 --save-traces --extra-instruction 'Solve concisely, avoid unnecessary steps.'/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 46800/" -e "s/ --generation-config vllm//" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "extra-instruction 'Solve concisely" $D/run_$NAME.sh && grep -q eval120_challenges $D/run_$NAME.sh && ! grep -q -- "--generation-config vllm" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4 h, preemptible: ARC-3 may append 'ARC-3: CLAIMS GPU' and it stops within 5 min; container direct-gh200)" >> $SCHED
( while sleep 300; do
    if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then
      pkill -f "direct_arm.py.*$NAME"; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
      echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
    pgrep -f "run_$NAME.sh" >/dev/null || break
  done ) &
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
