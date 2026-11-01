#!/bin/bash
# Pull RL checkpoints off Keith's node as they save (Jack 31-Oct: "checkpoints egress right after dropped, plus whatever is
# needed to resume"). Runs on this machine every EVERY s, into OUT (8T volume):
#   - every rank-0 adapter_stepK (adapter.safetensors + adapter.json + groups.jsonl), ranks 1.. only groups.jsonl (DP ranks
#     hold rank 0's adapter);
#   - the newest step's optimizer.pt (older ones dropped here), rl_log.jsonl, LINE_ENV, BASE_STEP, autotune_state.json, kit.txt
#     and fn_rl.log of every line, the generators' gen.log, the queue's latest.json / cooldown files, the monitor's metrics;
#   with that, kit.sh run D0 ... resumes from the newest step anywhere the kit is installed.
#   usage: H=ubuntu@204.52.23.187 bash scripts/keith_egress.sh      (log: OUT/egress.log; stop: kill the PID in OUT/egress.pid)
set -u
H=${H:?H=user@host}; R=${R:-/mnt/nvme/gb300_kit/work}; EVERY=${EVERY:-300}
OUT=${OUT:-/media/jcole75/8T/arc2026-runs/runs_20261101/b300_async}
KEY=$HOME/.ssh/arc2_gb300_ed25519; E="ssh -i $KEY -o ConnectTimeout=15 -o ServerAliveInterval=30"
mkdir -p $OUT; echo $$ > $OUT/egress.pid
while true; do
  t0=$(date +%s)
  rsync -a --partial -e "$E" \
    --include='runs/' --include='runs/*/' --include='runs/*/rl/' --include='runs/*/rl/adapter_step*/' \
    --include='runs/D0/rl/adapter_step*/adapter.safetensors' --include='runs/D0/rl/adapter_step*/adapter.json' \
    --include='runs/*/rl/adapter_step*/groups.jsonl' \
    --include='runs/*/rl/rl_log.jsonl' --include='runs/*/rl/LINE_ENV' --include='runs/*/rl/BASE_STEP' --include='runs/*/rl/autotune_state.json' \
    --include='runs/*/kit.txt' --include='runs/*/fn_rl.log' --include='runs/*/gen.log' --include='runs/run_async.txt' \
    --include='queue/' --include='queue/weights/' --include='queue/weights/latest.json' --include='queue/cooldown*.json' \
    --include='monitor/' --include='monitor/metrics.jsonl' --include='monitor/updates.json' \
    --exclude='*' $H:$R/ $OUT/ >> $OUT/egress.log 2>&1
  rc=$?
  # newest saved step's optimizer (rank 0): what a resume needs; older optimizers are not kept here
  k=$($E $H "ls -d $R/runs/D0/rl/adapter_step* 2>/dev/null | sed 's/.*step//' | sort -n | tail -1" 2>/dev/null)
  if [ -n "$k" ] && [ ! -f $OUT/runs/D0/rl/adapter_step$k/optimizer.pt ]; then
    rsync -a --partial -e "$E" $H:$R/runs/D0/rl/adapter_step$k/optimizer.pt $OUT/runs/D0/rl/adapter_step$k/ >> $OUT/egress.log 2>&1 \
      && find $OUT/runs/D0/rl -name optimizer.pt ! -path "*adapter_step$k/*" -delete
  fi
  echo "$(TZ=America/Chicago date '+%F %H:%M:%S') rc=$rc newest_step=${k:-none} adapters=$(ls -d $OUT/runs/D0/rl/adapter_step*/adapter.safetensors 2>/dev/null | wc -l) took=$(( $(date +%s) - t0 ))s" >> $OUT/egress.log
  sleep $EVERY
done
