#!/bin/bash
# Launch the RL lines, one per GPU, as many as host RAM fits (README "Lines"); rerun after an interruption: every line resumes from its
# own last saved step, running lines are left alone.  env: DOCKER, WORK, PER_LINE_GB (first-line estimate, default 280 = the GH200's
# ~270 GB), MARGIN (default 0.15), ONLY="A1 C" (launch just these).  Logs: work/runs/<LINE>/kit.txt, run.out; work/runs/run_all.txt
set -u
KIT=$(cd "$(dirname "$0")" && pwd); A=${WORK:-$KIT/work}; LOG=$A/runs/run_all.txt; mkdir -p $A/runs
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
avail_gb() { awk '/MemAvailable/{printf "%d", $2/1e6}' /proc/meminfo; }
total_gb() { awk '/MemTotal/{printf "%d", $2/1e6}' /proc/meminfo; }
# priority order; seeds differ from the GH200 line (20261026) so no two lines draw the same tasks
LINES=("K1 MODEL=k256 SEED=9001" "P1 SEED=7001 PASSK=2" "K2 MODEL=k256 SEED=9002 PASSK=2" "PT SEED=7003 PASSK=2 RTEMP=1.2"
       "K3 MODEL=k256 SEED=9003 PASSK=2" "W SEED=6001 PGHEAD=8192 PGMAX=32768" "K4 MODEL=k256 SEED=9004 PASSK=2 RTEMP=1.2")
# 10-30 split (coordinator): 4 keep256_reap lines from a fresh adapter (K1 control, K2/K3 pass@2, K4 pass@2 + T 1.2), 3 keep192 lines from
# step 40 (P1, PT, W); other approved keep192 lines by hand: A1 SEED=1001, P2 SEED=7002 PASSK=2, T SEED=8001 RTEMP=1.2, PL SEED=7004 PASSK=2 LR=2.5e-6
NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l); MARGIN=${MARGIN:-0.15}; per=${PER_LINE_GB:-280}
running() { local p=$A/runs/$1/run.pid; [ -f $p ] && kill -0 $(cat $p) 2>/dev/null; }
echo "$(ct) run_all: $NG GPUs, RAM $(total_gb) GB total / $(avail_gb) GB available, per-line estimate $per GB" | tee -a $LOG
used_gpus=" "; for L in $(ls $A/runs); do running $L && used_gpus+="$(cat $A/runs/$L/GPU) "; done
g=0
for spec in "${LINES[@]}"; do
  set -- $spec; L=$1; shift
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $L "* ]] && continue
  running $L && { echo "$(ct) $L already running on GPU $(cat $A/runs/$L/GPU)" | tee -a $LOG; continue; }
  while [[ "$used_gpus" == *" $g "* ]]; do g=$((g + 1)); done
  [ $g -ge $NG ] && { echo "$(ct) no free GPU for $L" | tee -a $LOG; break; }
  need=$(python3 -c "print(int($per * (1 + $MARGIN)))")
  [ $(avail_gb) -ge $need ] || { echo "$(ct) $L not launched: $(avail_gb) GB available < $need GB ($per GB + margin)" | tee -a $LOG; break; }
  mkdir -p $A/runs/$L; echo $g > $A/runs/$L/GPU; a0=$(avail_gb)
  nohup bash $KIT/kit.sh run $L $g "$@" > $A/runs/$L/run.out 2>&1 &
  echo "$(ct) launched $L on GPU $g ($*)" | tee -a $LOG; used_gpus+="$g "; sleep 5
  # wait until this line's trainer has loaded (rollouts started) to measure what a line really holds, then size the next one by it
  for i in $(seq 180); do grep -q '"t_rollout"\|rollout\|resumed from step' $A/runs/$L/fn_rl.log 2>/dev/null && break
    running $L || break; sleep 20; done
  sleep 120; d=$((a0 - $(avail_gb))); [ $d -gt 50 ] && per=$d
  echo "$(ct) $L: host RAM held about $d GB; next lines sized at $per GB" | tee -a $LOG
done
echo "$(ct) run_all done; running: $(for L in $(ls $A/runs); do running $L && printf '%s(GPU %s) ' $L $(cat $A/runs/$L/GPU); done)" | tee -a $LOG
