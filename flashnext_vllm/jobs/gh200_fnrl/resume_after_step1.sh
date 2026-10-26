#!/bin/bash
# 10-25/26: wait until step 1 of the running q71 is saved, stop it, resume from step 2 with the cheaper recipe
# (--pg-tokens headtail k=32k, 6 outputs x 8) without rerunning the gate.  Run on the GH200 in tmux.
set -u
RUN=${1:?run dir}; R=/home/ubuntu/arc2026-staged/fnrl_20261025
until [ -s $RUN/rl/rl_log.jsonl ] && [ -f $RUN/rl/adapter_step1/optimizer.pt ]; do sleep 60; done
sleep 30
echo "$(TZ=America/Chicago date '+%F %H:%M') step 1 saved; switching to headtail k=32k, 6x8" >> $RUN/steps.txt
tmux kill-session -t arc2-fnrl 2>/dev/null          # its EXIT trap may not run; clean up explicitly
sudo -n docker rm -f arc2-fnrl-serve arc2-fnrl-train >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $(basename $RUN) (step 1 done; resuming with the cheaper recipe)" >> /home/ubuntu/GH200_SCHEDULE.md
sleep 10
cd $R && tmux new -d -s arc2-fnrl "RLOUT=$RUN/rl SKIPCHECK=1 STEPS=22 SAVE=5 TPS=6 PGTOK=headtail PGMAX=32768 bash q71_fnrl_check.sh > q71_resume_\$(date +%Y%m%d_%H%M).log 2>&1"
