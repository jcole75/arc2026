#!/bin/bash
# keep192 RL windows on the GH200 (10-28/29; ARC-3 keeps its 18:15-08:00 night block): wait until NOTBEFORE, then for ARC-3's RELEASE line,
# no arc3-* container and the GPU under 4 GB; take the flock, write START, then run q93 FRESH (resume from the last saved step, autotune
# null-first, crash relaunch until RETRY_UNTIL) to a step-boundary stop by STOPAT (absolute date); q93 writes the single RELEASE.
# usage: STOPAT="2026-10-28 18:05" RETRY_UNTIL="2026-10-28 17:30" GIVEUP_CT="2026-10-28 17:00" [NOTBEFORE=...] TAG=a bash q94_overnight_waiter.sh
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; SCHED=/home/ubuntu/GH200_SCHEDULE.md; TAG=${TAG:-a}; LOG=/home/ubuntu/runs/q94_$TAG.txt
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
GIVEUP=$(TZ=America/Chicago date -d "$GIVEUP_CT" +%s); NB=$(TZ=America/Chicago date -d "${NOTBEFORE:-now}" +%s)
echo "$(ct) armed: not before ${NOTBEFORE:-now}, stop by $STOPAT, give up $GIVEUP_CT" >> $LOG
while [ $(date +%s) -lt $NB ]; do sleep 60; done
while claimed || sudo -n docker ps --format '{{.Names}}' | grep -q '^arc3-' \
      || [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -ge 4000 ]; do
  [ $(date +%s) -ge $GIVEUP ] && { echo "$(ct) gave up" >> $LOG; exit 1; }; sleep 60; done
NAME=fnrl_k192_$(TZ=America/Chicago date +%Y%m%d_%H%M)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (FN RL keep192 resume, autotune; containers arc2-fnrl-serve/arc2-fnrl-train port 18100; stops by $STOPAT CT)" >> $SCHED
echo "$(ct) GPU free; START $NAME" >> $LOG
exec env FRESH=1 P=$R/pending_q94 NAME0=$NAME LOG=$LOG WAITSESS=arc2-fnrl-q94$TAG ENDSPEC="$STOPAT" STOP_CT="$STOPAT" STEPMIN=${STEPMIN:-68} \
  RETRY_UNTIL="$RETRY_UNTIL" RUNENV="AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2" bash $R/q93_inplace_restart.sh
