#!/bin/bash
# Info-only profile of the keep192 RL trainer's PG backward without a restart (10-28): py-spy `record` hung on this process, so take
# `py-spy dump --nonblocking` snapshots (all threads, incl. the autograd thread running checkpoint recomputes) every INT s for DUR s once
# the training phase is on (a dump shows pg_backward), plus GPU utilization every 2 s.
O=/home/ubuntu/runs/q92_pyspy; mkdir -p $O/dumps; PID=$(pgrep -f "^python3 -u -m scripts.router_kd.fn_rl" | head -1)
until sudo -n py-spy dump --pid $PID --nonblocking 2>/dev/null | grep -q pg_backward; do sleep 10; done
echo "$(TZ=America/Chicago date '+%F %H:%M:%S') training phase; sampling pid $PID" >> $O/log.txt
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 2000 > $O/gpu_util_train.txt & G=$!
T0=$(date +%s); i=0
while [ $(( $(date +%s) - T0 )) -lt ${DUR:-900} ]; do
  sudo -n timeout 20 py-spy dump --pid $PID --nonblocking > $O/dumps/$(printf %05d $i).txt 2>&1; i=$((i+1)); sleep ${INT:-1}; done
kill $G; echo "$(TZ=America/Chicago date '+%F %H:%M:%S') done ($i dumps)" >> $O/log.txt
