#!/bin/bash
# OPSD privileged-feedback gap screen on the 3090 (ARC-2 request, Oct 10): replay the 167 chain conversations of wrong
# first answers with a follow-up naming the wrong cells, count fixes (Tufa's self-distillation law sizes RL/OPSD gain).
# Full attention, 140k context, 1 stream (histories ~50k median, up to ~165k; the few over ~123k cannot fit and error).
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
O=/media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_20261010; mkdir -p $O
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
log "START opsd_feedback_3090 (full 140000, 1 stream, sampling 1.0/20/0.95 sent per request)"
SEQS=1 start_retry full 140000 || { log "server failed for opsd_feedback_3090"; exit 1; }
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py \
  /media/jcole75/8T/arc2026-runs/lab_single_item/chain3_traces $O --base-url http://127.0.0.1:18090 --model q27 \
  --prompt feedback --solutions /home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json --max-tokens 16384 \
  --concurrency 1 --sampling 1.0,20,0.95 > $O/run.log 2>&1 || log "opsd replay exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $O/records.jsonl > $O/score.txt 2>&1
log "OPSD_DONE (score.txt)"
