#!/bin/bash
# Launcher for the DeepSeek V4 Flash 0731 REAP-K128 (Nickyang RAZOR E128of256, native MXFP4) panel_v60 on the GH200 (moeprune's
# q87, staged 10-26 20:45 CT; Jack: "I would just prune at 50% to start"). Waits for 08:00 CT, no open ARC-3 claim, and the
# keep64/48 KL rungs (q85) to finish, then runs q87 with STOP_CT 19:35. NOT started by default: one of three candidates for the
# 10-27 GPU day (unpruned dots3 FP8 panel q86 / keep115 remainder / this), Jack's call after the keep115 partial.
set -u
R=/home/ubuntu/arc2026-staged/dots3_reap; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=/home/ubuntu/runs/dots3_reap/q88_steps.txt
step() { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') $*" | tee -a $LOG; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
NOT_BEFORE=$(TZ=America/Chicago date -d "${START_AT:-2026-10-27 08:00}" +%s); GIVE_UP=$(TZ=America/Chicago date -d "${GIVE_UP_AT:-2026-10-27 12:00}" +%s)
step "waiting for ${START_AT:-2026-10-27 08:00} CT, no open ARC-3 claim, and the q85 KL rungs"
while [ $(date +%s) -lt $NOT_BEFORE ] || claimed; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "ARC-3 claim still open at give-up time; not starting"; exit 75; }; sleep 120; done
while tmux has-session -t arc2-dots3-kl6448wait 2>/dev/null && ! grep -qE "reapsum_48:|not starting" /home/ubuntu/runs/dots3_reap/q85_steps.txt 2>/dev/null; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "q85 rungs still running at give-up time; not starting"; exit 75; }; sleep 60; done
step "starting q87 (STOP_CT ${STOP_CT:-19:35})"
# EFFORT high (ARC Prize 56.0 %), not max (61.4 %): under our 64k cap the budget, not the ceiling, decides (dots3 lesson)
EFFORT=${EFFORT:-high} STOP_CT=${STOP_CT:-19:35} bash $R/q87_dsv4_k128_panel.sh; step "q87 rc=$? (effort ${EFFORT:-high})"
