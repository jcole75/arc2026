#!/bin/bash
# dots3 keep115 follow-up (coordinator 10-26, Jack's knee question): wait for ARC-3's window to end (08:00 CT 10-27, and no open
# ARC-3 CLAIMS line), then (1) q79 KL rung RUNGS="reapsum:115" on q78's keep192 traces (refs reapsum_96 +0.013 / 0.961,
# reapsum_128 +0.002 / 0.974); (2) only if keep115 d_nll <= GATE (+0.008), q80 panel_v60 on keep115 (10 lanes, 64k, seed 20261031,
# stop by 19:35) into its own PANEL_DIR.  Both take the flock, honour ARC-3 claims and write START/RELEASE themselves.
set -u
R=/home/ubuntu/arc2026-staged/dots3_reap; SCHED=/home/ubuntu/GH200_SCHEDULE.md; KL=/home/ubuntu/runs/dots3_reap/rungs/kl_reapsum_115.json
LOG=/home/ubuntu/runs/dots3_reap/q83_steps.txt; GATE=${GATE:-0.008}
step() { echo "$(TZ=America/Chicago date '+%F %H:%M:%S') $*" | tee -a $LOG; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
NOT_BEFORE=$(TZ=America/Chicago date -d "${START_AT:-2026-10-27 08:00}" +%s); GIVE_UP=$(TZ=America/Chicago date -d "${GIVE_UP_AT:-2026-10-27 16:00}" +%s)
step "waiting for ${START_AT:-2026-10-27 08:00} CT and no open ARC-3 claim"
while [ $(date +%s) -lt $NOT_BEFORE ] || claimed; do
  [ $(date +%s) -gt $GIVE_UP ] && { step "ARC-3 claim still open at give-up time; not starting"; exit 75; }; sleep 120; done
step "starting KL rung"
[ -f $KL ] && step "KL rung already done" || RUNGS="reapsum:115" bash $R/q79_dots3_reap_rungs.sh; step "q79 rc=$?: $(cat $KL 2>/dev/null)"
D=$(python3 -c "import json; print(json.load(open('$KL'))['d_nll'])" 2>/dev/null) || { step "no KL result; stopping"; exit 1; }
python3 -c "import sys; sys.exit(0 if $D <= $GATE else 1)" || { step "d_nll $D > $GATE: no panel"; exit 0; }
step "d_nll $D <= $GATE: panel_v60 on keep115"
M_OVERRIDE=/home/ubuntu/models/dots3-keep115-reapsum-int4 MASK_TAG=reapsum PANEL_DIR=/home/ubuntu/runs/dots3_panel_keep115 STOP_CT=19:35 \
  bash $R/q80_dots3_panel_fullkv.sh; step "q80 rc=$?: $(tail -1 /home/ubuntu/runs/dots3_panel_keep115/steps.txt 2>/dev/null)"
