#!/bin/bash
# dots3-note-prev on Kaggle-class 4x L4 via llama.cpp (10-26, Jack): bartowski's imatrix IQ2_XXS GGUF (75.8 GB, all 256
# experts at ~2.06 bits), prebuilt llama.cpp b11899 CUDA 12.8 x64 binaries (no build). vLLM's dots3 sparse-attention
# backend is Hopper-only, so llama.cpp is the candidate path on sm89. Stages:
#   1. load: all layers on GPU (-ngl 999, layer split over 4 GPUs), $SLOTS slots, ${CTX_PER_SLOT} ctx each, q8_0 KV.
#   2. throughput: SLOTS concurrent ARC prompts (~8-20k tokens) generating 3,072 tokens each; aggregate tok/s.
#   3. accuracy smoke: panel_v60 control (seed 20261031, ARC Prize prompt) at a 32k cap until the time budget ends.
# Results under /kaggle/working: llama_server.log, facts.txt, throughput.json, direct/ (records.jsonl, submission.json).
set -u
J=/kaggle/input/job; W=/kaggle/working; T=/tmp/llm; mkdir -p $T $W
SLOTS=${SLOTS:-8}; CTX_PER_SLOT=${CTX_PER_SLOT:-49152}; BUDGET=${BUDGET_SECONDS:-9600}; T0=$(date +%s)
log(){ echo "{\"t\": $(( $(date +%s) - T0 )), \"event\": \"$1\"${2:+, $2}}" | tee -a $W/events.jsonl; }
{ nvidia-smi; df -h / /tmp; free -g; nproc; } > $W/facts.txt 2>&1
log start "\"slots\": $SLOTS, \"ctx_per_slot\": $CTX_PER_SLOT"
cd $T
for f in llama-b11899-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b11899-bin-ubuntu-cuda-12.8-x64.tar.gz; do
  curl -sSL --retry 3 -o $f https://github.com/ggml-org/llama.cpp/releases/download/b11899/$f && tar xzf $f; done
BIN=$(dirname $(find $T -name llama-server -type f | head -1)); log binaries "\"bin\": \"$BIN\""
python3 -m pip install -q huggingface_hub hf_transfer >/dev/null 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY' > $W/download.log 2>&1
from huggingface_hub import snapshot_download
snapshot_download("bartowski/dots-studio_dots3-note-prev-GGUF", allow_patterns=["*IQ2_XXS*"], local_dir="/tmp/llm/gguf", max_workers=16)
print("DOWNLOAD_OK")
PY
grep -q DOWNLOAD_OK $W/download.log || { log download_failed; exit 1; }
M=$(ls $T/gguf/*/*IQ2_XXS-00001-of-*.gguf); log downloaded "\"gb\": $(du -sb $T/gguf | awk '{printf "%.1f", $1/1e9}')"
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}
$BIN/llama-server -m $M -ngl 999 -sm layer -c $(( SLOTS * CTX_PER_SLOT )) -np $SLOTS -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek -b 2048 -ub 512 --host 127.0.0.1 --port 8080 --no-webui > $W/llama_server.log 2>&1 &
SP=$!
for i in $(seq 360); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
if ! curl -sf http://127.0.0.1:8080/health >/dev/null; then log server_failed; tail -40 $W/llama_server.log; exit 1; fi
log server_ready
grep -i -E "KV|buffer size|offloaded|CUDA[0-9] model|compute buffer" $W/llama_server.log | head -30 > $W/memory_lines.txt
nvidia-smi --query-gpu=memory.used,memory.total --format=csv > $W/gpu_after_load.txt
python3 $J/throughput.py --base http://127.0.0.1:8080 --challenges $J/eval_challenges.json --n $SLOTS --gen 3072 \
  --out $W/throughput.json > $W/throughput.log 2>&1; log throughput "\"result\": $(cat $W/throughput.json 2>/dev/null || echo null)"
LEFT=$(( BUDGET - ($(date +%s) - T0) - 300 ))
if [ $LEFT -gt 600 ]; then
  timeout $LEFT python3 $J/direct_arm.py --challenges $J/eval_challenges.json --targets $J/panel_v60.json --out $W/direct \
    --base-url http://127.0.0.1:8080 --model dots3 --effort xhigh --max-tokens 32768 --attempts 1 --concurrency $SLOTS \
    --context-tokens $CTX_PER_SLOT --seed-base 20261031 --template $J/arcprize_system_prompt.txt --save-traces > $W/direct.log 2>&1
  log panel_done "\"left_s\": $LEFT"
fi
kill $SP; log end
