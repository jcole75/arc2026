#!/bin/bash
# ARC-2 standing job queue on the GH200 (10-13). Runs queue/*.sh in name order, one at a time, whenever the GPU is free
# (no compute process, no memhole container) and no ARC-3 claim/reservation line is active. Each job takes the lock
# itself. Finished jobs move to done/. Drop new jobs into queue/ at any time. Logs to runner.log.
set -u
Q=/home/ubuntu/arc2026-staged/memhole/gh200_queue; SCHED=/home/ubuntu/GH200_SCHEDULE.md; mkdir -p $Q/queue $Q/done $Q/logs
log() { echo "$(TZ=America/Chicago date '+%m-%d %H:%M') $*" >> $Q/runner.log; }
# claimed = the most recent ARC-3 claim/release line is a claim; only an explicit release ("GPU free for ARC-2", RELEASE, NO CLAIM) releases it (plain FINISH lines are sub-steps)
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
log "runner start"
while true; do
  J=$(ls $Q/queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$J" ]; then sleep 120; continue; fi
  if claimed || nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]" || sudo -n docker ps -q -f name=memhole | grep -q .; then sleep 120; continue; fi
  sleep 90   # confirm still free (lets a just-finished job's next step or ARC-3 grab it first)
  if claimed || nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]" || sudo -n docker ps -q -f name=memhole | grep -q .; then continue; fi
  B=$(basename $J .sh); log "run $B"; mv $J $Q/done/$B.sh
  bash $Q/done/$B.sh > $Q/logs/$B.log 2>&1; log "end $B rc=$?"
done
