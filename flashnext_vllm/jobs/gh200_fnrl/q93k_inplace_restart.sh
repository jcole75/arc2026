#!/bin/bash
# q93k (10-31): q93 with COOLDOWN overridable (keep256 PASSK line: COOLDOWN=1000, so all-right/all-wrong outputs never come back).
# (10-30: MASKN, BASERATES, SKIPCHECK=0 for a new mask's gate, SERVE_ENV via RUNENV)
# Reusable in-place restart of the keep192 RL run at the next step boundary (10-28), generalising q91: the running restarter (q91/q93),
# its q71 and the 18:10 stopper are SIGKILLed (no EXIT traps, so no schedule line), the containers removed, the files in $P staged, and
# q71 relaunched with NOSCHED=1 and $RUNENV (extra env, e.g. "AUTOTUNE=... ATSAMPLES=2").  Writes the day's single RELEASE at the end.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; P=${P:-$R/pending_q93}; SCHED=/home/ubuntu/GH200_SCHEDULE.md
RL=${RL:-/lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_20261027_0750/rl}; LOG=${LOG:-/home/ubuntu/runs/q93_inplace_restart.txt}
NAME0=${NAME0:-fnrl_check_20261028_0516}; RUNENV=${RUNENV:-}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
latest() { ls -d $RL/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1; }
# a step is complete once rl_log.jsonl records it (written after adapter, optimizer, groups.jsonl and merged_stepK) and is 30 s old
stable() { local f=$RL/rl_log.jsonl; [ "$(tail -1 $f 2>/dev/null | python3 -c 'import json,sys; print(json.loads(sys.stdin.read()).get("step"))' 2>/dev/null)" = "$1" ] \
  && [ $(( $(date +%s) - $(stat -c %Y $f) )) -ge 30 ]; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
if [ "${FRESH:-0}" != 1 ]; then   # FRESH=1: no run is live (a waiter started us after a release); skip the boundary wait and the kill
K0=$(latest); echo "$(ct) armed at step $K0 (RUNENV: $RUNENV); waiting for step $((K0+1)) to save" >> $LOG
until [ "$(latest)" -gt "$K0" ] && stable $(latest); do
  sudo -n docker ps -q -f name=arc2-fnrl-train | grep -q . || { echo "$(ct) trainer gone before the boundary; not restarting" >> $LOG; exit 1; }
  sleep 20; done
K=$(latest); echo "$(ct) step $K saved; stopping the old run in place" >> $LOG
for pid in $(pgrep -f "^bash .*(q91_k192_inplace_restart|q93k?_inplace_restart|q90_stop1810|q71_fnrl_check)\.sh"); do
  [ $pid = $$ ] || [ $pid = $PPID ] || kill -KILL $pid 2>/dev/null; done
tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null; tmux kill-session -t arc2-fnrl-stop1810 2>/dev/null
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
for i in $(seq 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 5; done
echo "$(ct) old run stopped (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)); staging $(ls $P | tr '\n' ' ')" >> $LOG
fi
B=$R/pre_q93_$(date +%H%M); mkdir -p $B; cp $R/q71_fnrl_check.sh $R/q90_stop1810.sh $B/; cp $R/src/scripts/router_kd/*.py $B/
for f in $P/*.py; do [ -e "$f" ] && cp $f $R/src/scripts/router_kd/; done
for f in $P/q71_fnrl_check.sh $P/q90_stop1810.sh $P/*.json; do [ -e "$f" ] && cp $f $R/; done
# attempts: a q71 that ends before 16:50 without a STOP_CT stop or an ARC-3 claim crashed: relaunch (up to 3 times; the 2nd and 3rd without
# RUNENV) instead of releasing the GPU (10-28 10:07: a crash released it and ARC-3's waiter claimed the rest of the day)
for KP in 1 $(seq 2 ${ATTEMPTS:-3} | sed "s/.*/0/"); do   # ATTEMPTS (10-30 open-ended hold): total q71 launches
  KS=$(latest); echo "$(ct) launching q71 from step $KS (attempt env: $([ $KP = 1 ] && echo "$RUNENV" || echo none))" >> $LOG
  tmux kill-session -t arc2-fnrl-stop1810b 2>/dev/null; tmux new-session -d -s arc2-fnrl-stop1810b "RL=$RL WAITSESS=${WAITSESS:-arc2-fnrl-q93} ENDSPEC='${ENDSPEC:-today 18:10}' STEPMIN=${STEPMIN:-80} bash $R/q90_stop1810.sh"
  cd $R && env NOSCHED=1 RLOUT=$RL SKIPCHECK=${SKIPCHECK:-1} MASKN=${MASKN:-keep192_reapsum_tau} STOP_CT="${STOP_CT:-19:40}" STEPS=${STEPS:-40} SAVE=1 LANES=64 TPS=8 \
    PGTOK=headtail PGMAX=12288 PGHEAD=4096 REWARD=correct_len TRAINGROUPS=mixed SAMPLER=weighted COOLDOWN=${COOLDOWN:-3} \
    PAIREDSTOP=0 ESTOP=0 BASERATES=${BASERATES:-$R/base_rates.json} FULLCHECK=0 FN_RL_EXACT_PIN=0 $([ $KP = 1 ] && echo "$RUNENV") \
    bash q71_fnrl_check.sh >> $LOG 2>&1
  echo "$(ct) q71 ended rc=$? at step $(latest)" >> $LOG
  OUTD=$(ls -td /lambda/nfs/east-3/arc2026-drm/runs/fnrl_check_* | head -1)
  grep -q "stopped at STOP_CT\|stopped for an ARC-3 claim" $OUTD/steps.txt 2>/dev/null && break
  grep -q "tolerant rl_check FAILED" $OUTD/steps.txt 2>/dev/null && { echo "$(ct) rl_check gate failed: not relaunching" >> $LOG; break; }
  [ $(date +%s) -lt $(TZ=America/Chicago date -d "${RETRY_UNTIL:-today 16:50}" +%s) ] && ! claimed || break
  sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1; sleep 30
done
sudo -n docker rm -f arc2-fnrl-train arc2-fnrl-serve >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $NAME0 (GPU free; ${MASKN:-keep192_reapsum_tau} RL ended at step $(latest))" >> $SCHED
