#!/bin/bash
# OPSD pass 3: rerun the 56 pass-2 follow-ups that got HTTP 400 (my context clamp undercounted: /tokenize drops the
# earlier reasoning_content), with the fixed count. Same settings as pass 2 (max 65,536 clamped to 140k, 1 stream).
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
P2=/media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_pass2_65k
P3=/media/jcole75/8T/arc2026-runs/lab_single_item/opsd_feedback_3090_pass3_65k; mkdir -p $P3/traces
TR=/media/jcole75/8T/arc2026-runs/lab_single_item/chain3_traces
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
.venv/bin/python - $P2/records.jsonl $TR $P3/traces <<'PY'
import json, os, sys
for r in map(json.loads, open(sys.argv[1])):
    if r.get("error"):
        f = f"{r['task']}_{r['test_index']}_a1.json.gz"
        if not os.path.exists(os.path.join(sys.argv[3], f)):
            os.symlink(os.path.join(sys.argv[2], f), os.path.join(sys.argv[3], f))
PY
log "START opsd pass3 ($(ls $P3/traces | wc -l) follow-ups that hit the clamp bug)"
SEQS=1 start_retry full 140000 || { log "server failed for opsd pass3"; exit 1; }
# count check against a known prompt size (135a2760_0 follow-up: 66,766 prompt tokens in pass 2)
.venv/bin/python - <<'PY' >> $P3/count_check.txt 2>&1
import gzip, json, urllib.request
def post(path, b):
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090" + path, json.dumps(b).encode(),
                                {"Content-Type": "application/json"})) as r:
        return json.loads(r.read())
d = json.load(gzip.open("/media/jcole75/8T/arc2026-runs/lab_single_item/chain3_traces/135a2760_0_a1.json.gz", "rt"))
m = d["messages"] + [{"role": "assistant", "content": d["content"], "reasoning_content": d["reasoning"]}, {"role": "user", "content": "x"}]
n = len(post("/tokenize", {"model": "q27", "messages": m, "add_generation_prompt": True, "chat_template_kwargs": {"reasoning_effort": "xhigh"}})["tokens"])
n2 = len(post("/tokenize", {"model": "q27", "prompt": d["reasoning"], "add_special_tokens": False})["tokens"])
print("135a2760 count", n, "+", n2, "=", n + n2, "vs actual ~66766 (feedback text differs slightly)")
PY
DIRECT_ARM_DIR=scripts .venv/bin/python scripts/second_guess/replay_second_guess.py $P3/traces $P3 \
  --base-url http://127.0.0.1:18090 --model q27 --prompt feedback \
  --solutions /home/jcole75/arc2026/data/arc-agi-2_evaluation_solutions.json --max-tokens 65536 --context-tokens 140000 \
  --concurrency 1 --sampling 1.0,20,0.95 > $P3/run.log 2>&1 || log "opsd pass3 exited nonzero"
stop_server
.venv/bin/python scripts/second_guess/score_second_guess.py $P3/records.jsonl > $P3/score.txt 2>&1
log "OPSD_PASS3_DONE (score.txt)"
