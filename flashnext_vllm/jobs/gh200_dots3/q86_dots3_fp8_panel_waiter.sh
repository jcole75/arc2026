#!/bin/bash
# Unpruned dots3 FP8 panel_v60 on the GH200 (Jack 10-26 19:58: "you are using solve values from reap96, which is probably collapsed").
# Waits for ARC-3's window to end (08:00 CT and no open claim), then runs q73 (FP8 unpruned, 215 GB CPU offload, 16 lanes, 64k cap,
# --resume) with an 11 h wall cap so it releases by ~19:40.  At ~74 tok/s that is ~2.9M tokens ≈ 50–55 of the 60 outputs; a second
# day finishes the rest.  NOT started by default: launch only on Jack's decision (it takes the whole ARC-2 GPU day and displaces
# the keep115 remainder and the keep64/48 rungs).
set -u
R=/home/ubuntu/arc2026-staged/dots3_reap; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=/home/ubuntu/runs/dots3_reap/q86_steps.txt
step() { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') $*" | tee -a $LOG; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
NOT_BEFORE=$(TZ=America/Chicago date -d "${START_AT:-2026-10-27 08:00}" +%s); GIVE_UP=$(TZ=America/Chicago date -d "${GIVE_UP_AT:-2026-10-27 12:00}" +%s)
step "waiting for ${START_AT:-2026-10-27 08:00} CT and no open ARC-3 claim"
while [ $(date +%s) -lt $NOT_BEFORE ] || claimed; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "ARC-3 claim still open at give-up time; not starting"; exit 75; }; sleep 120; done
# let the moeprune session's keep64/48 KL rungs (q85, ~20-25 min) go first: wait until its tmux session is gone or it reports
while tmux has-session -t arc2-dots3-kl6448wait 2>/dev/null && ! grep -qE "reapsum_48:|not starting" /home/ubuntu/runs/dots3_reap/q85_steps.txt 2>/dev/null; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "q85 rungs still running at give-up time; not starting"; exit 75; }; sleep 60; done
step "q85 rungs done or absent; taking the GPU"
# hours left until 19:00 CT today, minus the ~15 min load
LEFT_H=$(( ( $(TZ=America/Chicago date -d "today 19:00" +%s) - $(date +%s) ) / 3600 ))
step "starting q73 with DOTS_HOURS=$LEFT_H"
DOTS_HOURS=$LEFT_H DOTS_LANES=16 bash $R/q73_dots3_fp8_panel.sh; step "q73 rc=$?"
