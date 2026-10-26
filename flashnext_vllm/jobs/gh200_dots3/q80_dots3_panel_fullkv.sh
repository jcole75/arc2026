#!/bin/bash
# fullkv variant (10-26 18:48): keep115 is 84 GB vs keep96 74 GB, so --gpu-memory-utilization 0.85 left only 4.4 GiB of KV (107k tokens,
# 1.09x concurrency for 10 lanes -> preemption thrash); --kv-cache-memory 14 GB gives ~350k tokens like the keep96 run.
# dots3 keep96 int4 on panel_v60 (coordinator 10-26): the FN harness-control client settings (direct_arm, ARC Prize prompt, seed
# 20261031, 64k cap, chain tests, xhigh, --save-traces), the K=96 mask that won q79 (lower d_nll; bias if q79 has no answer), no
# offload, 10 lanes.  Waits for the q78/q79 chain (tmux arc2-dots3-reap) to end, then takes the flock; stops by STOP_CT (19:35).
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; R=/home/ubuntu/arc2026-staged/dots3_reap; HV=/home/ubuntu/arc2026-staged/hv_20261025
WS=/home/ubuntu/runs/dots3_reap; W=${PANEL_DIR:-/home/ubuntu/runs/dots3_panel}; mkdir -p $W; PORT=18093; C=arc2-dots3-panel; IMG=vllm/vllm-openai:v0.30.0
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
while tmux has-session -t arc2-dots3-reap 2>/dev/null; do sleep 60; done
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
MASK=$(python3 - <<'PY'
import json, os
d = "/home/ubuntu/runs/dots3_reap/rungs"
try:
    r, b = (json.load(open(f"{d}/kl_{t}_96.json")) for t in ("reapsum", "bias"))
    print("reapsum" if r["d_nll"] < b["d_nll"] else "bias")
except Exception:
    print("bias")
PY
)
M=/home/ubuntu/models/dots3-keep96-int4; [ "$MASK" = reapsum ] && M=/home/ubuntu/models/dots3-keep96-reapsum-int4
[ -f $M/CONVERT_RECEIPT.json ] || { M=/home/ubuntu/models/dots3-keep96-int4; MASK=bias; }
[ -n "${M_OVERRIDE:-}" ] && { M=$M_OVERRIDE; MASK=${MASK_TAG:-custom}; }   # q83: keep115 (PANEL_DIR keeps --resume off q80's run)
NAME=dots3_panel_$(basename $M | sed 's/^dots3-//; s/-int4$//')_$(TZ=America/Chicago date +%Y%m%d_%H%M)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (dots3 $(basename $M) on panel_v60, 10 lanes; container $C port $PORT; stops by ${STOP_CT:-19:35})" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
step "model $M (mask $MASK)"
sudo -n docker rm -f $C >/dev/null 2>&1
sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v $M:/models/m:ro \
  --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dots3 --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size 1 --max-model-len 98304 --max-num-seqs ${LANES:-10} --kv-cache-memory 14000000000 --max-num-batched-tokens 4096 \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' > $W/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail.log 2>&1; step "serve FAILED"; exit 1; fi; done
step "served in $(( $(date +%s) - T0 )) s; $(sudo -n docker logs $C 2>&1 | grep -E 'GPU KV cache size' | sed 's/.*\] //' | head -1)"
LEFT=$(( $(TZ=America/Chicago date -d "today ${STOP_CT:-19:35}" +%s) - $(date +%s) ))
( python3 $HV/direct_arm.py --challenges $HV/arc-agi-2_evaluation_challenges.json --targets $HV/panel_v60.json --out $W/run_$MASK \
    --base-url http://127.0.0.1:$PORT --model dots3 --effort xhigh --max-tokens 65536 --attempts 1 --concurrency ${LANES:-10} --chain-tests \
    --context-tokens 98304 --seed-base 20261031 --template $HV/arcprize_system_prompt.txt --resume --save-traces \
    --deadline-seconds $(( LEFT > 600 ? LEFT - 300 : 300 )) ) > $W/client_$MASK.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do claimed && { kill $CP; step "stopped for ARC-3 claim"; break; }; sleep 60; done
wait $CP 2>/dev/null
sudo -n docker logs $C > $W/server_$MASK.log 2>&1
python3 - $W/run_$MASK $R/eval_solutions.json <<'PY' | tee -a $W/steps.txt
import json, sys
from pathlib import Path
d, sol = Path(sys.argv[1]), json.load(open(sys.argv[2]))
recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if l.strip()]
fin = {}
for r in recs:
    fin[r.get("finish")] = fin.get(r.get("finish"), 0) + 1
solved = sum(1 for r in recs if r.get("grid") is not None and r["grid"] == sol[r["task"]][r["test_index"]])
nogrid = sum(1 for r in recs if r.get("finish") == "stop" and r.get("grid") is None)
toks = sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in recs)
print(json.dumps({"records": len(recs), "solved": solved, "finish": fin, "no_grid_stops": nogrid, "completion_tokens": toks}))
PY
