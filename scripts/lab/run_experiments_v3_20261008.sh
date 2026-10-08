#!/bin/bash
# Memory-hole experiments, v3 (user: head vs no-head was not apples to apples). Matched-budget controls: a no-head window
# equal to head + window, so both arms see the same number of reasoning tokens and only WHERE they come from differs.
#   W24k/K0 vs W16k/K8k (24,576 visible) ; W40k/K0 vs W32k/K8k (40,960 visible) ; then W64k/K8k.
# Takes over from v2: waits for the running W32k/K8k batch to finish, logs it, then continues.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
while pgrep -f "^.venv/bin/python scripts/lab/run_lab_batch.py --arm rswa32k_head8k" >/dev/null; do sleep 60; done
grep -q "FINISH rswa32k_head8k" $OUT/experiments.log || echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH rswa32k_head8k [v2 batch, logged by v3]" >> $OUT/experiments.log
arm() {
  NAME=$1 S=$2 C=$3; shift 3
  [ "$(ls $OUT/$NAME 2>/dev/null | wc -l)" -ge 24 ] && return
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME ($*) [v3 seqs=$S]" >> $OUT/experiments.log
  SEQS=$S start_retry "$@" || { echo "$(TZ=America/Chicago date '+%F %H:%M') server failed for $NAME [v3]" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency $C \
    --max-tokens 120000 >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME [v3]" >> $OUT/experiments.log
}
arm rswa24k_head0  3 3 rswa24576 0
arm rswa40k_head0  3 3 rswa40960 0
arm rswa64k_head8k 3 3 rswa65536 8192
echo "$(TZ=America/Chicago date '+%F %H:%M') V3_DONE" >> $OUT/experiments.log
