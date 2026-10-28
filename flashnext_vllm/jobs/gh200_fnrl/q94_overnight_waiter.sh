#!/bin/bash
# 10-28 overnight (coordinator; ARC-3 swap: ARC-2 holds the GH200 from ARC-3's RELEASE ~15:30 CT to 18:10 CT 10-29, coordinator update): wait for ARC-3's
# RELEASE line, no arc3-* container and the GPU under 4 GB, take the flock, write START, then run q93 FRESH (keep192 RL resume from the
# last saved step, autotune null-first, 3-retry relaunch) to a stop at 18:05 CT 10-29; q93 writes the single RELEASE at the end.
set -u
R=/home/ubuntu/arc2026-staged/fnrl_20261025; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=/home/ubuntu/runs/q94_overnight.txt
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
GIVEUP=$(TZ=America/Chicago date -d "${GIVEUP_CT:-2026-10-29 12:00}" +%s)
echo "$(ct) waiting for ARC-3's release (give up $(TZ=America/Chicago date -d @$GIVEUP '+%F %H:%M'))" >> $LOG
while claimed || sudo -n docker ps --format '{{.Names}}' | grep -q '^arc3-' \
      || [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -ge 4000 ]; do
  [ $(date +%s) -ge $GIVEUP ] && { echo "$(ct) gave up" >> $LOG; exit 1; }; sleep 60; done
NAME=fnrl_k192_overnight_$(TZ=America/Chicago date +%Y%m%d_%H%M)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (FN RL keep192 resume, autotune; containers arc2-fnrl-serve/arc2-fnrl-train port 18100; until 18:05 CT 10-29)" >> $SCHED
echo "$(ct) GPU free; START $NAME" >> $LOG
exec env FRESH=1 P=$R/pending_q94 NAME0=$NAME LOG=$LOG WAITSESS=arc2-fnrl-q94 ENDSPEC="2026-10-29 18:05" STOP_CT="2026-10-29 18:05" \
  RETRY_UNTIL="2026-10-29 17:00" RUNENV="AUTOTUNE=$R/autotune_candidates_20261028b.json ATSAMPLES=2" bash $R/q93_inplace_restart.sh
