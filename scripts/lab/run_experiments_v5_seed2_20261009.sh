#!/bin/bash
# Second sampling seed on panel16 for the length-gap question (ARC-2 main session suggestion, Oct 9): the 3090 W16k/K8k
# vs full-attention token ratio is ~1.0 on 24 items (CI 0.89-1.29) against 1.43 on the GH200. Same items, prompt,
# 120k cap and Kaggle sampling, seed 20260911 instead of 20260910, both arms re-sampled so the paired ratio has n=48.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
sarm() {  # name seqs concurrency server-args...
  NAME=$1 S=$2 C=$3; shift 3
  [ "$(ls $OUT/$NAME 2>/dev/null | wc -l)" -ge 24 ] && return
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME ($*) [v5 seed 20260911 seqs=$S]" >> $OUT/experiments.log
  SEQS=$S start_retry "$@" || { echo "$(TZ=America/Chicago date '+%F %H:%M') server failed for $NAME [v5]" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency $C \
    --max-tokens 120000 --seed 20260911 >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME [v5]" >> $OUT/experiments.log
}
sarm rswa16k_head8k_s2 3 3 rswa16384 8192
sarm full_attention_s2 1 1 full 140000
stop_server
echo "$(TZ=America/Chicago date '+%F %H:%M') V5_DONE" >> $OUT/experiments.log
