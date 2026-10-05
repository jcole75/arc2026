#!/bin/bash
# DeepConf arm: uncapped xhigh, 2 attempts, new seeds, top-20 logprobs summarized per attempt. Runs after the budget arms.
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=$D/deepconf_queue.log
until grep -q BUDGET_DONE $D/budget_queue.log 2>/dev/null; do sleep 60; done
# Mixed-pool PoE scoring (NVARC-93k top-2 + six 27B uncapped attempts), ~5 min, before the 27B server starts.
R=/lambda/nfs/east-3/arc2026-drm/runs; P=$R/poe_select_20261005
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START poe_select mixed pool (~6 min)" >> $SCHED
flock -w 900 /home/ubuntu/gh200_gpu.lock /lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python $D/poe_select.py \
  --challenges $D/challenges.json --candidates $R/nvarc_ttt_r11/nvarc93k_t16_holdout30/submission.json \
  $R/direct_xhigh_uncapped_a4_seed3_gh200_20261004/submission.json $R/direct_xhigh_uncapped_a2_gh200_20261004/submission.json \
  --model /home/ubuntu/arc2026/models/nvarc93k-kagglehub-cache/models/jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1 \
  --loader-dir $R/nvarc_ttt_r11/nvarc93k_t16_holdout30/extracted --views-permute 2 --solutions $P/holdout30_solutions.json \
  --out $P/poe_mixed.json > $P/run_mixed.log 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH poe_select mixed pool" >> $SCHED
NAME=direct_xhigh_uncapped_a2_seed5_logprobs_gh200_20261005; OUT=/lambda/nfs/east-3/arc2026-drm/runs/$NAME
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then echo "ARC-3 claimed; skip $NAME" >> $LOG; exit 0; fi
sed -e "s#direct_xhigh_96k_a2_gh200_20261002#$NAME#" \
    -e "s/--effort xhigh --max-tokens 98304 --attempts 2/--effort xhigh --max-tokens 245760 --attempts 2 --seed-base 20261105 --top-logprobs 20 --save-traces/" \
    -e "s/--deadline-seconds 12600/--deadline-seconds 30000/" $D/gh200_direct_run.sh > $D/run_$NAME.sh
grep -q "top-logprobs 20" $D/run_$NAME.sh || { echo "sed failed" >> $LOG; exit 1; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~3 h; container direct-gh200)" >> $SCHED
flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh >> $LOG 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
echo DEEPCONF_DONE >> $LOG
