#!/bin/bash
# Stop the q89 keep192 RL resume cleanly before ARC-3's 18:15 CT block (10-28): after each completed step (adapter_stepK/optimizer.pt
# stable for 60 s), stop if the next step cannot finish by 18:10 (step ~ STEPMIN min); hard stop at 18:10, never mid-save.
RL=${RL:-/lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_20261027_0750/rl}; LOG=/home/ubuntu/runs/q90_stop1810.txt
END=$(TZ=America/Chicago date -d "${ENDSPEC:-today 18:10}" +%s)   # ENDSPEC e.g. "tomorrow 07:50" (10-28 overnight); STEPMIN=${STEPMIN:-80}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
latest() { ls -d $RL/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
# a step is complete once rl_log.jsonl records it (written after adapter, optimizer, groups.jsonl and merged_stepK) and is 30 s old
stable() { local f=$RL/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
kill_run() { sudo -n docker rm -f arc2-fnrl-train >/dev/null 2>&1; echo "$(ct) stopped by q90 ($1); last saved step $(latest)" | tee -a $LOG; exit 0; }
until sudo -n docker ps -q -f name=arc2-fnrl-train | grep -q .; do tmux has-session -t ${WAITSESS:-arc2-fnrl-wait} 2>/dev/null || exit 0; sleep 30; done
echo "$(ct) armed: stop by 18:10, last saved step $(latest)" >> $LOG
while sudo -n docker ps -q -f name=arc2-fnrl-train | grep -q .; do
  now=$(date +%s); k=$(latest)
  if stable $k; then
    newest=$(stat -c %Y $RL/adapter_step$k/optimizer.pt)
    [ $now -ge $END ] && kill_run "18:10 reached"
    [ $(( now - newest )) -lt 600 ] && [ $(( now + STEPMIN * 60 )) -gt $END ] && kill_run "step $((k+1)) cannot finish by 18:10"
  elif [ $now -ge $((END + 300)) ]; then kill_run "18:15 hard stop"; fi
  sleep 30; done
echo "$(ct) run ended on its own" >> $LOG
