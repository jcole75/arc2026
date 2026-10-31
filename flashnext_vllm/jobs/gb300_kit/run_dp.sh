#!/bin/bash
# One adapter trained data-parallel over N GPUs (10-31): ranks D0..D(N-1) on GPUs 0..N-1, each its own server + task draws (seed 8000+rank),
# all starting from the bundled step; extra K=V go to every rank, R<r>_KEY=VAL env only to rank r (e.g. R1_CHUNK=32768 R1_CKPT=0) (e.g. TPS=24 LANES=192 CHUNK=16384 EXTRA=nvarc).  Autotune off by default
# (a trial step on one rank would stall the others).  usage: bash run_dp.sh [N=8] [K=V ...]   logs: work/runs/D<r>/kit.txt, work/runs/run_dp.txt
KIT=$(cd "$(dirname "$0")" && pwd); A=${WORK:-$KIT/work}; mkdir -p $A/runs $A/dp
N=8; [[ "${1:-}" == N=* ]] && { N=${1#N=}; shift; }
for r in $(seq 0 $((N - 1))); do
  PR=$(env | grep "^R${r}_" | sed "s/^R${r}_//" | tr '\n' ' ')   # per-rank overrides, e.g. R1_CHUNK=32768 R1_CKPT=0
  nohup bash $KIT/kit.sh run D$r $r DP=$N DPRANK=$r SEED=$((8000 + r)) AUTOTUNE=0 "$@" $PR > $A/runs/D$r.run.out 2>&1 &
  echo "$(TZ=America/Chicago date '+%F %H:%M:%S') launched D$r on GPU $r (DP=$N $* $PR)" | tee -a $A/runs/run_dp.txt; sleep 3
done
