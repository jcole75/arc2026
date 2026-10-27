#!/bin/bash
# DeepSeek V4 Flash 0731 RAZOR K128 (Nickyang/DeepSeek-V4-Flash-0731-RAZOR-156B-A13B-E128of256; 128/256 routed experts in every MoE
# layer incl. MTP; native MXFP4 experts + FP8-block rest, 82 GiB) on panel_v60 with the FN harness-control client settings (q80:
# direct_arm, ARC Prize prompt, seed 20261031, 64k cap, chain tests, 10 lanes, --save-traces).  Jack 10-26: "prune at 50% to start".
# vLLM 0.30 serves deepseek_v4 natively on sm90: FlashMLA sparse (major 9/10), Mxfp4MoEMethod (auto backend), its own tokenizer /
# renderer (no Jinja template) and reasoning parser.  Effort: EFFORT (default max) goes to direct_arm --effort = reasoning_effort.
# ARC Prize's verified ARC-AGI-2 scores for V4 Flash 0731: max 61.4 %, high 56.0 %, low 46.0 % (arcprize.org/results/deepseek-v4-flash-0731);
# the DSv4 tokenizer maps xhigh to "high" (checked on CPU 10-26), so pass EFFORT=max explicitly for the 61.4 % setting.
# KV: weights leave ~10 GiB on the 95.6 GiB card; DSv4's compressed KV (ratios 4/128, one 512-d latent) is small per token.
# Serve retries once with --cpu-offload-gb 8 if the first try fails.  Takes the flock, honours ARC-3 claims, stops by STOP_CT.
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; HV=/home/ubuntu/arc2026-staged/hv_20261025; R=/home/ubuntu/arc2026-staged/dots3_reap
M=${M:-/home/ubuntu/models/dsv4-flash-0731-razor-k128}; W=${PANEL_DIR:-/home/ubuntu/runs/dsv4_panel_k128}; mkdir -p $W
PORT=18095; C=arc2-dsv4-panel; IMG=vllm/vllm-openai:v0.30.0; LANES=${LANES:-10}
ct() { TZ=America/Chicago date '+%F %H:%M:%S'; }
step() { echo "$(ct) $*" | tee -a $W/steps.txt; }
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
[ -f $M/model.safetensors.index.json ] && [ $(ls $M/model-*.safetensors 2>/dev/null | wc -l) -eq 12 ] || { echo "model incomplete at $M"; exit 1; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
NAME=dsv4_k128_panel_$(TZ=America/Chicago date +%Y%m%d_%H%M)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (DeepSeek V4 Flash RAZOR K128 on panel_v60, effort ${EFFORT:-max}, $LANES lanes; container $C port $PORT; stops by ${STOP_CT:-19:35})" >> $SCHED
trap 'sudo -n docker rm -f $C >/dev/null 2>&1; echo "- $(TZ=America/Chicago date "+%F %H:%M") ARC-2: RELEASE $NAME (GPU free)" >> $SCHED' EXIT
serve() {
  sudo -n docker rm -f $C >/dev/null 2>&1
  sudo -n docker run -d --name $C --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v $M:/models/m:ro \
    --entrypoint python3 $IMG -m vllm.entrypoints.openai.api_server --model /models/m --served-model-name dsv4 --host 127.0.0.1 --port $PORT \
    --tensor-parallel-size 1 --max-model-len 98304 --max-num-seqs $LANES --gpu-memory-utilization ${UTIL:-0.94} --max-num-batched-tokens 4096 \
    --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --cpu-offload-gb $1 > $W/docker_run.out 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then sudo -n docker logs $C > $W/serve_fail_off$1.log 2>&1; return 1; fi; done
  step "served (offload $1 GB) in $(( $(date +%s) - T0 )) s; $(sudo -n docker logs $C 2>&1 | grep -E 'GPU KV cache size|MoE backend|attention backend' | sed 's/.*\] //' | head -3 | tr '\n' ' ')"
}
serve ${OFFLOAD:-0} || { step "serve failed (offload ${OFFLOAD:-0}): $(grep -E 'Error|error' $W/serve_fail_off${OFFLOAD:-0}.log | tail -1 | cut -c1-200)"; serve 8 || { step "serve FAILED"; exit 1; }; }
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"dsv4","messages":[{"role":"user","content":"What is 17*23? Answer with the number."}],"max_tokens":2048}' > $W/smoke.json
step "smoke: $(python3 -c "import json;c=json.load(open('$W/smoke.json'))['choices'][0]['message'];print(repr((c.get('content') or '')[:80]), 'reasoning', len(c.get('reasoning_content') or c.get('reasoning') or ''))" 2>&1 | tail -1)"
LEFT=$(( $(TZ=America/Chicago date -d "today ${STOP_CT:-19:35}" +%s) - $(date +%s) ))
( python3 $HV/direct_arm.py --challenges $HV/arc-agi-2_evaluation_challenges.json --targets $HV/panel_v60.json --out $W/run \
    --base-url http://127.0.0.1:$PORT --model dsv4 --effort ${EFFORT:-max} --max-tokens 65536 --attempts 1 --concurrency $LANES --chain-tests \
    --context-tokens 98304 --seed-base 20261031 --template $HV/arcprize_system_prompt.txt --resume --save-traces \
    --deadline-seconds $(( LEFT > 600 ? LEFT - 300 : 300 )) ) > $W/client.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do claimed && { kill $CP; step "stopped for ARC-3 claim"; break; }; sleep 60; done
wait $CP 2>/dev/null
sudo -n docker logs $C > $W/server.log 2>&1
python3 - $W/run $R/eval_solutions.json <<'PY' | tee -a $W/steps.txt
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
