#!/bin/bash
# 10-30 (Son/coordinator: RL the model we submit): after keep192 step $K192 saves, stop the keep192 run in place (wrappers first,
# then containers; no schedule line), wait for the keep256_reap prune, then start a fresh keep256_reap RL run with q93 (FRESH=1,
# tolerant gate first, the entry's skip-4 on the RL server, today's recipe) in $RL.  The ARC-2 GPU claim of 10-30 07:32 stands.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; A=/lambda/nfs/east-3/arc2026-drm; LOG=/home/ubuntu/runs/q97_k256_switch.txt
OLD=$A/runs/fnrl_k192_from33_20261030/rl; K192=${K192:-39}; RL=${RL:-$A/runs/fnrl_k256_20261030/rl}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
stable() { local f=$OLD/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
echo "$(ct) armed: waiting for keep192 step $K192" >> $LOG
until stable $K192 && [ -f $OLD/merged_step$K192.safetensors ]; do
  sleep 20; done
echo "$(ct) keep192 step $K192 saved; stopping the keep192 run" >> $LOG
for pid in $(pgrep -f "^bash .*(q93_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do kill -KILL $pid 2>/dev/null; done
tmux kill-session -t arc2-fnrl-q96 2>/dev/null; tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
cp $R/pending_q97/q93_inplace_restart.sh $R/   # staged here, not over the running q93 (bash reads a running script lazily)
echo "$(ct) keep192 stopped at step $K192 (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1))" >> $LOG
until [ -f $A/models/albucino-keep256-reap/PRUNE_RECEIPT.json ]; do sleep 30; done
echo "$(ct) prune ready; launching keep256_reap RL in $RL" >> $LOG; mkdir -p $RL
tmux new-session -d -s arc2-fnrl-q97 "RL=$RL FRESH=1 P=$R/pending_q97 NAME0=fnrl_k256_20261030 LOG=/home/ubuntu/runs/q97_k256.txt WAITSESS=arc2-fnrl-q97 \
  MASKN=keep256_reap SKIPCHECK=0 SERVE_ENV='ARC2_FNX_SKIP_EXPERTS=4 ARC2_FNX_SKIP_MIN_ROWS=8' SEGTOK=8192 CHUNK=8192 \
  ENDSPEC='2026-11-03 08:00' STOP_CT='2026-11-03 08:00' RETRY_UNTIL='2026-11-03 08:00' STEPMIN=84 STEPS=200 ATTEMPTS=1000 \
  LR=5e-6 LENSOFT=32768 CAPPEN=0.5 RUNENV= bash $R/q93_inplace_restart.sh"
echo "$(ct) launched tmux arc2-fnrl-q97" >> $LOG
