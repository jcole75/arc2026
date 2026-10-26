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
# the release binaries need glibc 2.38 (Ubuntu 24.04); Kaggle's image is older, so build b11899 for sm89 from source
# (the same build would ship in a Kaggle dataset). Resumable: a finished build is reused after a preemption.
BIN=$W/llama_build/bin
if [ ! -x $BIN/llama-server ]; then
  NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1)
  log build_start "\"nvcc\": \"$NVCC\""
  rm -rf $T/llama.cpp && git clone -q --depth 1 --branch b11899 https://github.com/ggml-org/llama.cpp $T/llama.cpp
  cmake -S $T/llama.cpp -B $W/llama_build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=$NVCC \
    -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release > $W/build.log 2>&1 \
    && cmake --build $W/llama_build --target llama-server -j $(nproc) >> $W/build.log 2>&1
  [ -x $BIN/llama-server ] || { log build_failed; tail -30 $W/build.log; exit 1; }
fi
log binaries "\"bin\": \"$BIN\""
python3 -m pip install -q huggingface_hub hf_transfer >/dev/null 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY' > $W/download.log 2>&1
from huggingface_hub import snapshot_download
snapshot_download("bartowski/dots-studio_dots3-note-prev-GGUF", allow_patterns=["*IQ2_XXS*"], local_dir="/tmp/llm/gguf", max_workers=16)
print("DOWNLOAD_OK")
PY
grep -q DOWNLOAD_OK $W/download.log || { log download_failed; exit 1; }
M=$(ls $T/gguf/*/*IQ2_XXS-00001-of-*.gguf)
# expert-order check: the GGUF's blk.1.exp_probs_b must equal HF layer 1's gate.e_score_correction_bias (dumped on the
# GH200), so REAP masks made on the HF/vLLM side index the same experts in the GGUF
python3 -m pip install -q gguf==0.17.1 >/dev/null 2>&1
python3 - "$M" $J/dots3_bias_l1.json > $W/expert_order.json 2>&1 <<'PY'
import json, sys, numpy as np, gguf
r = gguf.GGUFReader(sys.argv[1]); t = {x.name: x for x in r.tensors}
name = next(n for n in t if n.startswith("blk.1.exp_probs_b"))
g = np.asarray(t[name].data, dtype=np.float64).reshape(-1)
raw = json.load(open(sys.argv[2])); h = np.asarray(raw.get("values", raw.get("bias")) if isinstance(raw, dict) else raw, dtype=np.float64).reshape(-1)
print(json.dumps({"tensor": name, "n": int(g.size), "max_abs_diff_same_order": float(np.max(np.abs(g - h))),
                  "same_order": bool(np.allclose(g, h, atol=1e-2)), "first": g[:4].round(3).tolist()}))
PY
log expert_order "\"result\": $(cat $W/expert_order.json | tail -1)"
log downloaded "\"gb\": $(du -sb $T/gguf | awk '{printf "%.1f", $1/1e9}')"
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
