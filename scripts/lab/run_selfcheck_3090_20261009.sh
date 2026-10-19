#!/bin/bash
# 3090 cross-check of the GH200 gate 2b (R-SWA decode vs teacher-forced prefill past eviction), int8 KV + ALIGN16:
#   SA3: full attention (decode/prefill noise floor), SD3c: W16k/K8k with ARC_RSWA_PREFIX_MAX = the trace's prompt
#   length, so the re-score masks exactly as the decode did (scripts/lab/patch_rswa_prefix_max.py).
# Waits for the grid-format arms (V4_DONE) so it never shares the server with them.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
T=/media/jcole75/8T/arc2026-runs/lab_single_item/0934a4d8_0_a1.json.gz
D=/media/jcole75/8T/arc2026-runs/lab_single_item/selfcheck_3090_20261009; mkdir -p $D
X="scripts/memhole/rswa_exactness.py --trace $T --out $D --base-url http://127.0.0.1:18090 --model q27 --selfcheck-tokens 40000"
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
until grep -q V4_DONE $OUT/experiments.log; do sleep 120; done
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }

log "START selfcheck SA3 (full 140000)"
SEQS=1 start_retry full 140000 || { log "server failed for SA3"; exit 1; }
N=$(.venv/bin/python - "$T" <<'EOF'
import gzip, json, sys, urllib.request
m = json.load(gzip.open(sys.argv[1], "rt"))["messages"]
b = {"model": "q27", "messages": m, "add_generation_prompt": True, "chat_template_kwargs": {"reasoning_effort": "xhigh"}}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/tokenize", json.dumps(b).encode(),
                                                  {"Content-Type": "application/json"}))
print(len(json.loads(r.read())["tokens"]))
EOF
)
echo "$N" > $D/n_prompt.txt; log "selfcheck prompt tokens on the 3090: $N (GH200 13992)"
.venv/bin/python $X --tag SA3 >> $D/run.log 2>&1 || log "SA3 failed"

log "START selfcheck SD3c (rswa16384 head 8192, ARC_RSWA_PREFIX_MAX=$N)"
ARC_RSWA_PREFIX_MAX=$N SEQS=1 start_retry rswa16384 8192 || { log "server failed for SD3c"; exit 1; }
grep -q "ARC_RSWA_PREFIX_MAX=$N" /media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/cmd.txt || log "WARNING: ARC_RSWA_PREFIX_MAX not in server env"
.venv/bin/python $X --tag SD3c >> $D/run.log 2>&1 || log "SD3c failed"
stop_server
.venv/bin/python scripts/memhole/rswa_exactness.py --out $D --selfcheck-compare SA3 SD3c > $D/compare_self_3090.txt 2>&1
log "SELFCHECK_DONE (compare_self_3090.txt)"
