#!/bin/bash
# Pass 2 of the OPSD feedback screen: rerun the follow-ups that hit the 16k cap (or errored on context) with up to 65,536
# tokens, clamped per request to what the history leaves in the 140k context. Waits for pass 1 (OPSD_DONE).
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
P1=/media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_20261010
P2=/media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_pass2_65k; mkdir -p $P2/traces
TR=/media/jcole75/8T/arc2026-runs/lab_single_item/chain3_traces
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
until grep -qE "OPSD_DONE|server failed for opsd" $OUT/experiments.log; do sleep 120; done
.venv/bin/python - $P1/records.jsonl $TR $P2/traces <<'PY'
import json, os, sys
n = 0
for r in map(json.loads, open(sys.argv[1])):
    if r.get("skipped") or not (r.get("finish") == "length" or r.get("error")):
        continue
    f = f"{r['task']}_{r['test_index']}_a1.json.gz"
    if not os.path.exists(os.path.join(sys.argv[3], f)):
        os.symlink(os.path.join(sys.argv[2], f), os.path.join(sys.argv[3], f)); n += 1
print(n)
PY
log "START opsd pass2 ($(ls $P2/traces | wc -l) capped/errored follow-ups, max 65536 clamped to 140k context)"
SEQS=1 start_retry full 140000 || { log "server failed for opsd pass2"; exit 1; }
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py $P2/traces $P2 \
  --base-url http://127.0.0.1:18090 --model q27 --prompt feedback \
  --solutions /home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json --max-tokens 65536 --context-tokens 140000 \
  --concurrency 1 --sampling 1.0,20,0.95 > $P2/run.log 2>&1 || log "opsd pass2 exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $P2/records.jsonl > $P2/score.txt 2>&1
log "OPSD_PASS2_DONE (score.txt)"
