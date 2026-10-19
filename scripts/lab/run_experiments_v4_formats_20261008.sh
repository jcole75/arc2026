#!/bin/bash
# Grid-format arms on the 3090 (user request): json_compact and letters, Kaggle prompt, on the W40k/K0 setup, which
# matched full attention on this panel (14 vs 13/24). 2 streams: 3 fill the 3090 pool at ~35k generated each (before the window evicts) and thrash. Baseline: rswa40k_head0 (JSON, 14/24).
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
farm() {  # name grid_format
  NAME=$1 GF=$2
  [ "$(ls $OUT/$NAME 2>/dev/null | wc -l)" -ge 24 ] && return
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME (rswa40960 0, grid $GF) [v4 seqs=2]" >> $OUT/experiments.log
  SEQS=2 start_retry rswa40960 0 || { echo "$(TZ=America/Chicago date '+%F %H:%M') server failed for $NAME [v4]" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency 2 \
    --max-tokens 120000 --grid-format $GF >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME [v4]" >> $OUT/experiments.log
}
farm w40k_json_compact json_compact
farm w40k_letters letters
echo "$(TZ=America/Chicago date '+%F %H:%M') V4_DONE" >> $OUT/experiments.log
