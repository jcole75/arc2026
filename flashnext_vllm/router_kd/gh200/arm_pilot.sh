#!/bin/bash
# Wait for the ARC-3 window, then run the pilot (pilot.sh refuses unless the pre-flight passed).  Start in tmux:
#   tmux new -d -s arc3-rkd-pilot 'bash .../arm_pilot.sh pilot-20261022 08:00'
#   tmux new -d -s arc3-rkd 'SCRIPT=kd_run.sh MSE_WEIGHT=1 bash .../arm_pilot.sh kd-20261023-mse1 08:00'
TAG=${1:?tag}; START_CT=${2:-08:00}
D="$(dirname "$0")"
now=$(date +%s); start=$(TZ=America/Chicago date -d "today $START_CT" +%s)
[ $start -gt $now ] || start=$(TZ=America/Chicago date -d "tomorrow $START_CT" +%s)   # the NEXT start time
echo "pilot $TAG armed for $(TZ=America/Chicago date -d @$start '+%F %H:%M CT')"
sleep $(( start - now ))
exec bash "$D/${SCRIPT:-pilot.sh}" "$TAG"      # SCRIPT=kd_run.sh arms a train-only run instead
