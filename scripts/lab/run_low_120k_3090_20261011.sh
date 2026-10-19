#!/bin/bash
# Direct low effort on panel16 at the same 120k cap as the xhigh arms (the 16k-capped low_first hit the cap on 21/24),
# then the verify_alt xhigh follow-up on the low answers. Compare low alone, xhigh ∪ low vs xhigh ∪ xhigh, tokens.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
V=/media/jcole75/8T/arc2026-runs/lab_single_item/low120k_then_verify_20261011; mkdir -p $V/traces
log "START low_120k (panel16, effort low, 120k cap, full attention 1 stream)"
SEQS=1 start_retry full 140000 || { log "server failed for low_120k"; exit 1; }
.venv/bin/python scripts/lab/run_lab_batch.py --arm low_120k --items scripts/lab/panel16_items.json --effort low \
  --max-tokens 120000 --concurrency 1 >> $OUT/low_120k.log 2>&1
log "FINISH low_120k"
.venv/bin/python - $OUT/low_120k $V/traces <<'PY'
import glob, gzip, json, os, sys
for f in glob.glob(os.path.join(sys.argv[1], "*.json.gz")):
    r = json.load(gzip.open(f))
    d = {"task": r["task"], "test_index": r["test_index"], "finish": r["finish"], "messages": [{"role": "user", "content": r["prompt"]}],
         "content": r["content"] or "", "reasoning": r["reasoning"] or "", "chain_step": 0}
    json.dump(d, gzip.open(os.path.join(sys.argv[2], f"{r['task']}_{r['test_index']}_a1.json.gz"), "wt"))
PY
log "START verify_alt after low_120k (xhigh follow-up, 65k cap clamped to 140k, 1 stream)"
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py $V/traces $V \
  --base-url http://127.0.0.1:18090 --model q27 --prompt verify_alt --effort xhigh --max-tokens 65536 \
  --context-tokens 140000 --concurrency 1 --sampling 1.0,20,0.95 --seed 3000 > $V/run.log 2>&1 || log "low120k verify replay exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $V/records.jsonl > $V/score.txt 2>&1
log "LOW120K_DONE (score.txt)"
