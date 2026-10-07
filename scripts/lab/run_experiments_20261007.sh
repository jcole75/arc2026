#!/bin/bash
# 3090 memory-hole experiments (user request 2026-10-07): panel of the 16 smallest public-eval tasks (24 outputs), xhigh,
# 1 attempt, seed 20260910, Kaggle sampling, 120k-token cap for every arm. One server config per arm.
set -u
cd /home/jcole75/arc2026
L=/media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/server.log
OUT=/media/jcole75/8T/arc2026-runs/lab_single_item/batch; mkdir -p $OUT
stop_server() {
  P=$(pgrep -f "^/home/jcole75/vllm030-3090-env/bin/python3 /home/jcole75/vllm030-3090-env/bin/vllm serve")
  [ -n "$P" ] && kill $P
  for i in $(seq 60); do pgrep -f "^/home/jcole75/vllm030-3090-env/bin/python3 /home/jcole75/vllm030-3090-env/bin/vllm serve" >/dev/null || return 0; sleep 2; done
}
start_server() {  # args for serve_lab_3090.sh; SEQS from env
  stop_server; : > $L
  (setsid nohup bash scripts/lab/serve_lab_3090.sh "$@" >/dev/null 2>&1 &)
  for i in $(seq 120); do
    grep -q "Application startup complete" $L 2>/dev/null && return 0
    grep -q "Engine core initialization failed" $L 2>/dev/null && return 1
    sleep 10
  done; return 1
}
arm() {  # name seqs concurrency server-args...
  NAME=$1 S=$2 C=$3; shift 3
  echo "$(TZ=America/Chicago date '+%F %H:%M') START $NAME ($*)" >> $OUT/experiments.log
  SEQS=$S start_server "$@" || { echo "$(date) server failed for $NAME" >> $OUT/experiments.log; return; }
  .venv/bin/python scripts/lab/run_lab_batch.py --arm $NAME --items scripts/lab/panel16_items.json --concurrency $C \
    --max-tokens 120000 >> $OUT/$NAME.log 2>&1
  echo "$(TZ=America/Chicago date '+%F %H:%M') FINISH $NAME" >> $OUT/experiments.log
}
arm rswa16k_head0  6 6 rswa16384 0
arm rswa16k_head8k 6 6 rswa16384 8192
arm rswa32k_head8k 6 6 rswa32768 8192
arm rswa64k_head8k 6 6 rswa65536 8192
arm full_attention 1 1 full 140000
echo "$(TZ=America/Chicago date '+%F %H:%M') ALL_DONE" >> $OUT/experiments.log
