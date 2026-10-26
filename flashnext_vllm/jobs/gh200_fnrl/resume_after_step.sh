#!/bin/bash
# Restart the running q71 at a step boundary with new settings (10-26: after step 5 -> paired readout, weighted sampler, cooldown,
# allwrong 0.5, headtail 16k).  Waits for adapter_step$N + merged_step$N (and base_rates.json if BASERATES is set), stops the run,
# relaunches q71 on the same rl/ dir with SKIPCHECK=1 and the given env.  usage: resume_after_step.sh RUN_DIR N "ENV=... ENV=..."
set -u
RUN=${1:?run dir}; N=${2:?step}; ENVS=${3:-}; R=/home/ubuntu/arc2026-staged/fnrl_20261025
until [ -f $RUN/rl/adapter_step$N/optimizer.pt ] && [ -f $RUN/rl/merged_step$N.safetensors ] && \
      { ! echo "$ENVS" | grep -q BASERATES || [ -s $R/base_rates.json ]; }; do sleep 60; done
sleep 120   # merged file fully written
echo "$(TZ=America/Chicago date '+%F %H:%M') step $N saved; restarting with: $ENVS" >> $RUN/steps.txt
tmux kill-session -t arc2-fnrl 2>/dev/null
sudo -n docker rm -f arc2-fnrl-serve arc2-fnrl-train >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE fn_rl (step $N done; restarting with new settings)" >> /home/ubuntu/GH200_SCHEDULE.md
sleep 10
cd $R && tmux new -d -s arc2-fnrl "env RLOUT=$RUN/rl SKIPCHECK=1 STEPS=22 SAVE=5 $ENVS bash q71_fnrl_check.sh > q71_resume_s${N}_\$(date +%Y%m%d_%H%M).log 2>&1"
