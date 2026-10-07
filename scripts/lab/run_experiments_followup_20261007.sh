#!/bin/bash
# Follow-up to run_experiments_20261007.sh: after it finishes, rerun arms whose server failed to start (GPU memory not yet
# released after the previous server stopped). Adds a pause and one retry around each server start.
set -u
cd /home/jcole75/arc2026
OUT=/media/jcole75/8T/arc2026-runs/lab_single_item/batch
until grep -q "ALL_DONE" $OUT/experiments.log 2>/dev/null; do sleep 60; done
source <(sed -n '/^L=/,/^}$/p' scripts/lab/run_experiments_20261007.sh | sed '/^arm() {/,$d')   # L, OUT, stop_server, start_server
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
arm() {
  NAME=$1 S=$2 C=$3; shift 3
  [ "$(ls $OUT/$NAME 2>/dev/null | wc -l)" -ge 24 ] && return
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME ($*) [followup]" >> $OUT/experiments.log
  SEQS=$S start_retry "$@" || { echo "$(date) server failed for $NAME [followup]" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency $C \
    --max-tokens 120000 >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME [followup]" >> $OUT/experiments.log
}
arm rswa16k_head0  6 6 rswa16384 0
arm rswa16k_head8k 6 6 rswa16384 8192
arm rswa32k_head8k 6 6 rswa32768 8192
arm rswa64k_head8k 6 6 rswa65536 8192
arm full_attention 1 1 full 140000
echo "$(TZ=America/Chicago date '+%F %H:%M') FOLLOWUP_DONE" >> $OUT/experiments.log
