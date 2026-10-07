#!/bin/bash
# Memory-hole experiments, v2: v1 ran 6 concurrent requests per window arm and thrashed (KV pool over-subscribed by long
# attempts; the MTP drafter's KV group is likely not windowed, so per-request memory still grows). 3 concurrent, a
# pause + one retry around every server start, resume (finished items are skipped). Order puts the head-vs-no-head
# comparison first.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
arm() {
  NAME=$1 S=$2 C=$3; shift 3
  [ "$(ls $OUT/$NAME 2>/dev/null | wc -l)" -ge 24 ] && return
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME ($*) [v2 seqs=$S]" >> $OUT/experiments.log
  SEQS=$S start_retry "$@" || { echo "$(TZ=America/Chicago date '+%F %H:%M') server failed for $NAME [v2]" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency $C \
    --max-tokens 120000 >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME [v2]" >> $OUT/experiments.log
}
arm rswa16k_head8k 3 3 rswa16384 8192
arm rswa16k_head0  3 3 rswa16384 0
arm full_attention 1 1 full 140000
arm rswa32k_head8k 3 3 rswa32768 8192
arm rswa64k_head8k 3 3 rswa65536 8192
echo "$(TZ=America/Chicago date '+%F %H:%M') V2_DONE" >> $OUT/experiments.log
