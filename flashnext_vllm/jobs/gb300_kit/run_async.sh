#!/bin/bash
# Asynchronous RL on one host (10-31, Jack + Son: "the GPUs keep churning out plays with the latest model while others train"):
# generators G0..G(NGEN-1) on the first NGEN GPUs (server + fn_rl_gen.py each, LANES samples in flight, cap MAXTOK) feed work/queue;
# trainer ranks D0..D(NTRAIN-1) on the next NTRAIN GPUs train ONE adapter data-parallel on AG groups per update in total (split across
# ranks), rank 0 publishes merged weights to work/queue/weights after each update and every generator loads them in flight.
# All ranks start from the bundled step (or resume from their own last step).  Extra K=V go to every trainer rank.
#   usage: bash run_async.sh [NGEN=2] [NTRAIN=6] [LANES=256] [MAXTOK=65536] [AG=6] [STALE=12] [MAXREADY=18] [MODEL=k256 SKIP=0] [K=V ...]
#   (MODEL=k256 SKIP=0: keep256_reap from a fresh adapter, served without skip-4 like the entry; default: keep192 from the bundled step)
#   stop:  bash kit.sh stop all; touch work/queue/STOP_GEN        logs: work/runs/{G*,D*}/kit.txt, gen.log, fn_rl.log; work/runs/run_async.txt
KIT=$(cd "$(dirname "$0")" && pwd); A=${WORK:-$KIT/work}; mkdir -p $A/runs $A/dp $A/queue
# defaults (Codex review 10-31): AG = one group per trainer rank (ceil(AG / NTRAIN) per rank, so AG=8 on 6 ranks was 12);
# STALE 12 because a 64k answer at ~25-40 tok/s per lane takes 20-30 min while an update takes ~4 min; MAXREADY caps the unclaimed
# backlog so surplus generation does not just go stale
NGEN=2 NTRAIN=6 LANES=256 MAXTOK=65536 AG=6 STALE=12 MAXREADY=18; TR=()
GM=()   # MODEL / SKIP / EXTRA (pool) go to the generators too (trainers and generators must serve the same model)
for kv in "$@"; do case $kv in NGEN=*|NTRAIN=*|LANES=*|MAXTOK=*|AG=*|STALE=*|MAXREADY=*) eval "${kv%%=*}=${kv#*=}";; MODEL=*|SKIP=*|EXTRA=*) GM+=("$kv"); TR+=("$kv");; *) TR+=("$kv");; esac; done
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
# trainers first: rank 0 publishes the starting weights, which every generator loads before its first request
for r in $(seq 0 $((NTRAIN - 1))); do g=$((NGEN + r))
  NLINES=$NTRAIN nohup bash $KIT/kit.sh run D$r $g ASYNC=1 DP=$NTRAIN DPRANK=$r SEED=$((8000 + r)) AUTOTUNE=0 AG=$AG STALE=$STALE "${TR[@]}" > $A/runs/D$r.run.out 2>&1 &
  echo "$(ct) launched trainer D$r on GPU $g (DP=$NTRAIN AG=$AG STALE=$STALE ${TR[*]})" | tee -a $A/runs/run_async.txt; sleep 3
done
for j in $(seq 0 $((NGEN - 1))); do
  nohup bash $KIT/kit.sh gen G$j $j LANES=$LANES MAXTOK=$MAXTOK MAXREADY=$MAXREADY SEED=$((7100 + j)) "${GM[@]}" > $A/runs/G$j.run.out 2>&1 &
  echo "$(ct) launched generator G$j on GPU $j ($LANES lanes, cap $MAXTOK)" | tee -a $A/runs/run_async.txt; sleep 3
done
echo "$(ct) monitor: python3 $KIT/monitor.py --work $A   (dashboard on http://127.0.0.1:8090)" | tee -a $A/runs/run_async.txt
