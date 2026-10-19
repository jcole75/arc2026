#!/bin/bash
# 3090 sampled selfcheck (the greedy one looped by 16-24k): SA3s full attention, SD3cs W16k/K8k + prefix clamp.
set -u
cd /home/jcole75/arc2026
source <(sed -n "/^L=/,/^arm() {/p" scripts/lab/run_experiments_20261007.sh | sed "\$d")   # L, OUT, stop_server, start_server
T=/media/jcole75/8T/arc2026-runs/lab_single_item/0934a4d8_0_a1.json.gz
D=/media/jcole75/8T/arc2026-runs/lab_single_item/selfcheck_3090_20261009
X="scripts/lab/selfcheck_sampled.py --trace $T --out $D"
log() { echo "$(TZ=America/Chicago date '+%F %H:%M') $*" >> $OUT/experiments.log; }
start_retry() { for t in 1 2; do sleep 20; start_server "$@" && return 0; stop_server; done; return 1; }
log "START sampled selfcheck SA3s (full 140000)"
SEQS=1 start_retry full 140000 || { log "server failed for SA3s"; exit 1; }
.venv/bin/python $X --tag SA3s >> $D/run.log 2>&1 || log "SA3s failed"
log "START sampled selfcheck SD3cs (rswa16384 8192, ARC_RSWA_PREFIX_MAX=13992)"
ARC_RSWA_PREFIX_MAX=13992 SEQS=1 start_retry rswa16384 8192 || { log "server failed for SD3cs"; exit 1; }
grep -q "ARC_RSWA_PREFIX_MAX=13992" /media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/cmd.txt || log "WARNING: clamp env not in server env"
.venv/bin/python $X --tag SD3cs >> $D/run.log 2>&1 || log "SD3cs failed"
stop_server
.venv/bin/python scripts/lab/selfcheck_sampled.py --out $D --compare SA3s SD3cs > $D/compare_sampled_3090.txt 2>&1
log "SAMPLED_SELFCHECK_DONE (compare_sampled_3090.txt)"
