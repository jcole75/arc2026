#!/bin/bash
# Extend the live keep192 RL run past its 18:05 stop to END (Jack 10-29 16:40: run through the night) without touching the trainer:
# SIGKILL the q94b/q93/q71 wrapper shells and the q90 stopper (no EXIT traps, so no RELEASE line and no container removal), then
# adopt the running arc2-fnrl-train/arc2-fnrl-serve containers: a fresh q90 stops between steps by END.  If the trainer ends any
# other way before RETRY_UNTIL (crash, or its STEPS=40 limit), q93 FRESH relaunches from the last saved step (STEPS=60, LR from env)
# and writes the single RELEASE; otherwise this script writes it.
# usage: LR=5e-6 END="2026-10-30 08:00" RETRY_UNTIL="2026-10-30 07:00" NAME0=fnrl_k192_20261029_0619 bash q95_extend_overnight.sh
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=${LOG:-/home/ubuntu/runs/q95_overnight.txt}
RL=/lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_20261027_0750/rl; Q90LOG=/home/ubuntu/runs/q90_stop1810.txt
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
latest() { ls -d $RL/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
running() { sudo -n docker ps -q -f name=arc2-fnrl-train | grep -q .; }
running || { echo "$(ct) no live trainer; not adopting" >> $LOG; exit 1; }
for pid in $(pgrep -f "^bash .*(q94_overnight_waiter|q93_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do   # never the tmux server (its argv names q94)
  [ $pid = $$ ] || [ $pid = $PPID ] || kill -KILL $pid 2>/dev/null; done
tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null; tmux kill-session -t arc2-fnrl-q94b 2>/dev/null
running || { echo "$(ct) trainer vanished while adopting" >> $LOG; }
N0=$(wc -l < $Q90LOG 2>/dev/null || echo 0)
echo "$(ct) adopted the live run at step $(latest); stop by $END, crash relaunch until $RETRY_UNTIL, LR $LR" >> $LOG
tmux new-session -d -s arc2-fnrl-stop1810b "WAITSESS=arc2-fnrl-q95 ENDSPEC='$END' STEPMIN=${STEPMIN:-68} bash $R/q90_stop1810.sh"
while running; do sleep 60; done
sleep 30
if tail -n +$((N0 + 1)) $Q90LOG 2>/dev/null | grep -q "stopped by q90"; then
  echo "$(ct) q90 stopped the run at step $(latest)" >> $LOG
elif [ $(date +%s) -lt $(TZ=America/Chicago date -d "$RETRY_UNTIL" +%s) ]; then
  echo "$(ct) trainer ended at step $(latest) without a q90 stop; relaunching via q93" >> $LOG
  tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null; sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1; sleep 20
  exec env FRESH=1 P=$R/pending_q95 NAME0=$NAME0 LOG=$LOG WAITSESS=arc2-fnrl-q95 ENDSPEC="$END" STOP_CT="$END" STEPMIN=${STEPMIN:-68} \
    STEPS=60 RETRY_UNTIL="$RETRY_UNTIL" RUNENV="" bash $R/q93_inplace_restart.sh
else
  echo "$(ct) trainer ended at step $(latest) after $RETRY_UNTIL" >> $LOG
fi
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $NAME0 (GPU free; keep192 RL ended at step $(latest))" >> $SCHED
