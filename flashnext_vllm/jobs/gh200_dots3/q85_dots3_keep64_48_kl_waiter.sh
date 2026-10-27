#!/bin/bash
# dots3 REAP50-class KL rungs (coordinator 10-26 19:2x): after the keep115 panel chain is done (tmux arc2-dots3-k115now and the q83
# waiter arc2-dots3-k115wait both gone), not before 08:00 CT 10-27 and with no open ARC-3 claim, run q79 RUNGS="reapsum:64 reapsum:48"
# on q78's keep192 traces.  The int4 models come from q82 (K=64, K=48; CPU, built tonight).  Gives up at 16:00.
set -u
R=/home/ubuntu/arc2026-staged/dots3_reap; SCHED=/home/ubuntu/GH200_SCHEDULE.md; LOG=/home/ubuntu/runs/dots3_reap/q85_steps.txt
step() { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') $*" | tee -a $LOG; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
NOT_BEFORE=$(TZ=America/Chicago date -d "${START_AT:-2026-10-27 08:00}" +%s); GIVE_UP=$(TZ=America/Chicago date -d "${GIVE_UP_AT:-2026-10-27 16:00}" +%s)
step "waiting: ${START_AT:-2026-10-27 08:00} CT, keep115 panel chain done, no open ARC-3 claim"
while [ $(date +%s) -lt $NOT_BEFORE ] || claimed || tmux has-session -t arc2-dots3-k115now 2>/dev/null || tmux has-session -t arc2-dots3-k115wait 2>/dev/null; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "still blocked at give-up time; not starting"; exit 75; }; sleep 120; done
for K in 64 48; do [ -f /home/ubuntu/models/dots3-keep$K-reapsum-int4/CONVERT_RECEIPT.json ] || step "keep$K int4 missing (q79 will try a GPU build)"; done
step "starting KL rungs 64, 48"
RUNGS="reapsum:64 reapsum:48" bash $R/q79_dots3_reap_rungs.sh; step "q79 rc=$?"
for K in 64 48; do step "reapsum_$K: $(cat /home/ubuntu/runs/dots3_reap/rungs/kl_reapsum_$K.json 2>/dev/null)"; done
