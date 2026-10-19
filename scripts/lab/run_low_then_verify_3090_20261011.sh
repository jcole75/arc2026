#!/bin/bash
# User idea (Oct 10): cheap first pass at LOW reasoning effort, then the self-verification follow-up at xhigh in the same
# conversation ("verify_alt": check the rule on every training pair, fix it, else give the best alternative), on panel16
# (24 outputs). Compare pass@2 and tokens with the xhigh single attempts already on the panel (full_attention s1/s2:
# 13 and 11 of 24 at ~60k tokens each). Prior: low effort alone solved 1/50 on holdout30 (GH200, Oct 3).
# Waits for the overnight verify_alt replay (VERIFY_ALT_DONE).
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
until grep -qE "VERIFY_ALT_DONE|server failed for verify_alt" $OUT/experiments.log; do sleep 120; done
V=/media/jcole75/8T/arc2026-runs/lab_single_item/low_then_verify_20261011; mkdir -p $V/traces

log "START low_first (panel16, effort low, 16k cap, 3 streams)"
SEQS=3 start_retry full 140000 || { log "server failed for low_first"; exit 1; }
.venv/bin/python scripts/lab/run_lab_batch.py --arm low_first --items scripts/lab/panel16_items.json --effort low \
  --max-tokens 16384 --concurrency 3 >> $OUT/low_first.log 2>&1
log "FINISH low_first"
.venv/bin/python - $OUT/low_first $V/traces <<'PY'
import glob, gzip, json, os, sys
for f in glob.glob(os.path.join(sys.argv[1], "*.json.gz")):
    r = json.load(gzip.open(f))
    d = {"task": r["task"], "test_index": r["test_index"], "finish": r["finish"], "messages": [{"role": "user", "content": r["prompt"]}],
         "content": r["content"] or "", "reasoning": r["reasoning"] or "", "chain_step": 0}
    json.dump(d, gzip.open(os.path.join(sys.argv[2], f"{r['task']}_{r['test_index']}_a1.json.gz"), "wt"))
PY

log "START verify_alt after low_first (xhigh follow-up, 65k cap clamped to 140k, 2 streams)"
SEQS=2 start_retry full 140000 || { log "server failed for low_then_verify"; exit 1; }
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py $V/traces $V \
  --base-url http://127.0.0.1:18090 --model q27 --prompt verify_alt --effort xhigh --max-tokens 65536 \
  --context-tokens 140000 --concurrency 2 --sampling 1.0,20,0.95 --seed 3000 > $V/run.log 2>&1 || log "low_then_verify replay exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $V/records.jsonl > $V/score.txt 2>&1
log "LOW_THEN_VERIFY_DONE (score.txt)"
