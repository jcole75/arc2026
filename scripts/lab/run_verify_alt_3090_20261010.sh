#!/bin/bash
# Self-verification second answer (ARC-2 request, Oct 10): replay the 97 chain conversations whose first answer is wrong
# with the "verify_alt" follow-up (check the rule on every training pair, fix it or give the best alternative grid).
# Early 3090 read for the GH200 run. Full attention, 140k context, 1 stream, 32k cap clamped to the context.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
TR=/media/jcole75/8T/arc2026-runs/lab_single_item/chain3_traces
O=/media/jcole75/8T/arc2026-runs/lab_single_item/verify_alt_3090_20261010; mkdir -p $O/traces
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
.venv/bin/python - /media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_20261010/records.jsonl $TR $O/traces <<'PY'
import json, os, sys
for r in map(json.loads, open(sys.argv[1])):
    if not r.get("skipped"):   # pass 1 asked exactly the wrong-first-answer items
        f = f"{r['task']}_{r['test_index']}_a1.json.gz"
        if not os.path.exists(os.path.join(sys.argv[3], f)):
            os.symlink(os.path.join(sys.argv[2], f), os.path.join(sys.argv[3], f))
PY
log "START verify_alt_3090 ($(ls $O/traces | wc -l) wrong-first conversations, 32k cap, seed 3000)"
SEQS=1 start_retry full 140000 || { log "server failed for verify_alt_3090"; exit 1; }
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py $O/traces $O \
  --base-url http://127.0.0.1:18090 --model q27 --prompt verify_alt --max-tokens 32768 --context-tokens 140000 \
  --concurrency 1 --sampling 1.0,20,0.95 --seed 3000 > $O/run.log 2>&1 || log "verify_alt replay exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $O/records.jsonl > $O/score.txt 2>&1
log "VERIFY_ALT_DONE (score.txt)"
