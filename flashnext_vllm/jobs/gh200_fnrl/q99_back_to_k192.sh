#!/bin/bash
# 10-30 19:25 (Jack: "switch the gh200 back, the 192 is now ahead"): stop keep256_reap RL (at step $K256 if it saves by $BY,
# else mid-step; wrappers first, then containers; dir kept), then resume keep192 in fnrl_k192_from33_20261030 from adapter_step39
# with the step-39 recipe (q96's env: weighted base_rates, AUTOTUNE incumbent segment 8192, no skip-4).  No schedule line.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; LOG=/home/ubuntu/runs/q99_back_to_k192.txt
OLD=$A/runs/fnrl_k256_20261030/rl; K256=${K256:-2}; BY=$(TZ=America/Chicago date -d "${BY:-today 19:33}" +%s)
RL=$A/runs/fnrl_k192_from33_20261030/rl
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
stable() { local f=$OLD/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
echo "$(ct) armed: keep256 step $K256 or the deadline" >> $LOG
until stable $K256 || [ $(date +%s) -ge $BY ]; do sleep 15; done
stable $K256 && echo "$(ct) keep256 step $K256 saved" >> $LOG || echo "$(ct) deadline: stopping keep256 mid-step $K256" >> $LOG
for pid in $(pgrep -f "^bash .*(q93_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do kill -KILL $pid 2>/dev/null; done
tmux kill-session -t arc2-fnrl-q97 2>/dev/null; tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
echo "$(ct) keep256 stopped (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)); resuming keep192 from step 39" >> $LOG
tmux new-session -d -s arc2-fnrl-q99 "RL=$RL FRESH=1 P=$R/pending_q97 NAME0=fnrl_k192_from33_20261030 LOG=/home/ubuntu/runs/q99_k192.txt WAITSESS=arc2-fnrl-q99 \
  ENDSPEC='2026-11-03 08:00' STOP_CT='2026-11-03 08:00' RETRY_UNTIL='2026-11-03 08:00' STEPMIN=84 STEPS=200 ATTEMPTS=1000 \
  LR=5e-6 LENSOFT=32768 CAPPEN=0.5 RUNENV='AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2' bash $R/q93_inplace_restart.sh"
echo "$(ct) launched tmux arc2-fnrl-q99" >> $LOG
