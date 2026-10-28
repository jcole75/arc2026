#!/bin/bash
# In-place restart of the keep192 RL run at the next step boundary (coordinator + Jack 10-28): head 4k + tail 8k PG window and an
# info-only fla kernel parity on the first step.  Writes NO line to GH200_SCHEDULE.md until the restarted run has ended and its
# containers are gone (ARC-3's waiter fires on any ARC-2 RELEASE line): the old q71 bash is SIGKILLed (no EXIT trap), the containers
# removed, the new code staged, q71 relaunched with NOSCHED=1, and the day's single RELEASE written here at the end.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; P=$R/pending_q91; SCHED=/home/ubuntu/GH200_SCHEDULE.md
RL=/lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_20261027_0750/rl; LOG=/home/ubuntu/runs/q91_inplace_restart.txt
NAME0=${NAME0:-fnrl_check_20261028_0516}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
latest() { ls -d $RL/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
# a step is complete once rl_log.jsonl records it (written after adapter, optimizer, groups.jsonl and merged_stepK) and is 30 s old
stable() { local f=$RL/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
K0=$(latest); echo "$(ct) armed at step $K0; waiting for step $((K0+1)) to save" >> $LOG
until [ "$(latest)" -gt "$K0" ] && stable $(latest); do
  sudo -n docker ps -q -f name=arc2-fnrl-train | grep -q . || { echo "$(ct) trainer gone before the boundary; not restarting" >> $LOG; exit 1; }
  sleep 20; done
K=$(latest); echo "$(ct) step $K saved; stopping the old run in place" >> $LOG
pkill -KILL -f "bash /home/ubuntu/arc2026-staged/fnrl_20261025/q90_stop1810.sh"
for pid in $(pgrep -f "^bash q71_fnrl_check.sh"); do kill -KILL $pid; done
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
echo "$(ct) old run stopped (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)); staging new code" >> $LOG
mkdir -p $R/pre_q91 && cp $R/q71_fnrl_check.sh $R/q90_stop1810.sh $R/pre_q91/ && cp $R/src/scripts/router_kd/{fn_rl,lora,checkpoint}.py $R/pre_q91/
cp $P/fn_rl.py $P/lora.py $P/checkpoint.py $R/src/scripts/router_kd/ && cp $P/q71_fnrl_check.sh $P/q90_stop1810.sh $R/
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
# attempt 1 runs the info-only fla parity; if it ends without saving a step (a Triton fault can kill the process), attempt 2 runs without it
for KP in ${KPARITY:-4} 0; do
  KS=$(latest); echo "$(ct) launching q71 (KPARITY=$KP) from step $KS" >> $LOG
  tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null; tmux new-session -d -s arc2-fnrl-stop1810b "WAITSESS=arc2-fnrl-q91 bash $R/q90_stop1810.sh"
  cd $R && env NOSCHED=1 RLOUT=$RL SKIPCHECK=1 MASKN=keep192_reapsum_tau STOP_CT=19:40 STEPS=40 SAVE=1 LANES=64 TPS=8 \
    PGTOK=headtail PGMAX=12288 PGHEAD=4096 KPARITY=$([ $KP = 0 ] || echo $KP) REWARD=correct_len TRAINGROUPS=mixed SAMPLER=weighted COOLDOWN=3 \
    PAIREDSTOP=0 ESTOP=0 BASERATES=$R/base_rates.json FULLCHECK=0 FN_RL_EXACT_PIN=0 bash q71_fnrl_check.sh >> $LOG 2>&1
  echo "$(ct) q71 ended rc=$? at step $(latest)" >> $LOG
  [ "$(latest)" = "$KS" ] && [ $KP != 0 ] && [ $(date +%s) -lt $(TZ=America/Chicago date -d "today 16:50" +%s) ] && ! claimed || break
  sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1; sleep 30
done
echo "$(ct) restarted run ended rc=$?; last saved step $(latest)" >> $LOG
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $NAME0 (GPU free; keep192 RL ended at step $(latest))" >> $SCHED
