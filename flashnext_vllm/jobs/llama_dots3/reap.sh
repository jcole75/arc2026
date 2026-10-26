#!/bin/bash
# dots3 IQ2_XXS pruned with a REAP mask on 4x L4 (Jack 10-26 ~11:55 CT: "apply the reap mask to the q2 and run on l4",
# "do reap96 first, because we want speed even if it hurts a little"). The mask is $J/mask.json in the GGUF pruner format
# {"<layer>": [kept ids]} (q78 keep{K}_{crit}_uniform.gguf.json). The unpruned IQ2 under -sm layer gave 12k prefill
# 40 tok/s and B=1 decode 14 tok/s (sweep 10-26), so a short diagnosis comes first: llama-bench pp/tg at two ubatch sizes
# and both KV types with GPU/CPU utilisation sampled, plus the scheduler's graph split count (a CPU fallback shows as
# extra splits and busy CPUs with idle GPUs). Then the server at $SLOTS slots, throughput, and panel_v60 at a 32k cap.
set -u
J=/kaggle/input/job; W=/kaggle/working; T=/tmp/llm; mkdir -p $T $W
SLOTS=${SLOTS:-24}; CTX_PER_SLOT=${CTX_PER_SLOT:-40960}; BUDGET=${BUDGET_SECONDS:-9000}; UB=${UB:-512}; T0=$(date +%s)
log(){ echo "{\"t\": $(( $(date +%s) - T0 )), \"event\": \"$1\"${2:+, $2}}" | tee -a $W/events.jsonl; }
{ nvidia-smi; df -h / /tmp; free -g; nproc; } > $W/facts.txt 2>&1
log start "\"slots\": $SLOTS, \"ctx_per_slot\": $CTX_PER_SLOT, \"mask\": \"$(python3 -c "import json;m=json.load(open('$J/mask.json'));print(len(m), len(next(iter(m.values()))))")\""
BIN=$W/llama_build/bin
if [ ! -x $BIN/llama-server ] || [ ! -x $BIN/llama-bench ]; then
  NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1)
  rm -rf $T/llama.cpp && git clone -q --depth 1 --branch b11899 https://github.com/ggml-org/llama.cpp $T/llama.cpp
  # dots3's 33 SWA layers run absorbed MLA at D_K 1088 / D_V 1024; CUDA flash attention has no kernel above 576, so with
  # -fa on the scheduler silently put every SWA attention on the CPU (prefill 40-90 tok/s, GPUs idle). Use the plain
  # mul_mat + soft_max path for heads wider than 576 (SWA n_kv is <= window + ubatch, so the KQ buffer stays small);
  # the 13 DSA layers (576/512) keep flash attention.
  if [ "${FA_WIDE_PATCH:-1}" = 1 ]; then
    sed -i 's/const bool use_flash_attn = cparams.flash_attn \&\& kq_b == nullptr;/const bool use_flash_attn = cparams.flash_attn \&\& kq_b == nullptr \&\& q->ne[0] <= 576;/' $T/llama.cpp/src/llama-graph.cpp
    grep -q 'q->ne\[0\] <= 576;' $T/llama.cpp/src/llama-graph.cpp && log fa_wide_patch || { log fa_wide_patch_failed; exit 1; }
  fi
  cmake -S $T/llama.cpp -B $W/llama_build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=$NVCC \
    -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release > $W/build.log 2>&1 \
    && cmake --build $W/llama_build --target llama-server llama-bench -j $(nproc) >> $W/build.log 2>&1
  [ -x $BIN/llama-server ] || { log build_failed; tail -30 $W/build.log; exit 1; }
fi
log built
python3 -m pip install -q huggingface_hub hf_transfer gguf==0.17.1 numpy >/dev/null 2>&1
P=$T/pruned.gguf
if [ ! -s $P ]; then
  HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('bartowski/dots-studio_dots3-note-prev-GGUF', allow_patterns=['*IQ2_XXS*'], local_dir='/tmp/llm/gguf', max_workers=16)
print('DOWNLOAD_OK')" > $W/download.log 2>&1
  grep -q DOWNLOAD_OK $W/download.log || { log download_failed; exit 1; }
  M=$(ls $T/gguf/*/*IQ2_XXS-00001-of-*.gguf); log downloaded
  python3 $J/gguf_prune_experts.py $M $P --mask $J/mask.json > $W/prune.log 2>&1 || { log prune_failed; tail -5 $W/prune.log; exit 1; }
  cp $T/pruned.prune.json $W/ 2>/dev/null; rm -f $T/gguf/*/*IQ2_XXS-*.gguf
fi
log pruned "\"gb\": $(du -sb $P | awk '{printf "%.1f", $1/1e9}'), \"prune\": $(tail -1 $W/prune.log 2>/dev/null || echo null)"
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}

# --- diagnosis (~10 min): utilisation sampled once a second while llama-bench runs
( nvidia-smi dmon -s u -d 2 > $W/dmon.txt 2>&1 & echo $! > $T/dmon.pid; top -b -d 2 -n 400 | grep -E "^%Cpu|llama" > $W/top.txt 2>&1 ) &
for kv in ${BENCH_KV:-f16}; do
  timeout 600 $BIN/llama-bench -m $P -ngl 999 -sm layer -fa 1 -ctk $kv -ctv $kv -p 2048 -n 32 -d 0,8192 -ub 512,2048 -r 1 -o md \
    > $W/llama_bench_$kv.md 2> $W/llama_bench_$kv.err
  log bench "\"kv\": \"$kv\", \"rc\": $?, \"rows\": \"$(grep '^| ' $W/llama_bench_$kv.md | tail -n +3 | awk -F'|' '{printf "%s%s ub%s %s", (NR>1?"; ":""), $(NF-2), $(NF-4), $(NF-1)}' | tr -s ' ')\""
done
kill $(cat $T/dmon.pid) 2>/dev/null; pkill -f "top -b" 2>/dev/null

# --- server; GGML_SCHED_DEBUG=1 logs the backend of every split once at graph build (CPU splits = fallback)
GGML_SCHED_DEBUG=1 $BIN/llama-server -m $P -ngl 999 -sm layer -c $(( SLOTS * CTX_PER_SLOT )) -np $SLOTS -fa on -ctk ${KV:-f16} -ctv ${KV:-f16} \
  --jinja --reasoning-format deepseek -b 2048 -ub $UB -lv 3 --host 127.0.0.1 --port 8080 --no-webui > $W/llama_server.log 2>&1 &
SP=$!
for i in $(seq 360); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
if ! curl -sf http://127.0.0.1:8080/health >/dev/null; then log server_failed; tail -40 $W/llama_server.log; exit 1; fi
grep -iE "graph splits|n_splits|KV buffer|compute buffer|model buffer|offloaded" $W/llama_server.log | head -40 > $W/memory_lines.txt
log server_ready "\"cpu_split_lines\": $(grep -ciE 'split #[0-9]+: CPU' $W/llama_server.log)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv > $W/gpu_after_load.txt
timeout 1800 python3 $J/throughput.py --base http://127.0.0.1:8080 --challenges $J/eval_challenges.json --n $SLOTS --gen 3072 \
  --out $W/throughput.json > $W/throughput.log 2>&1; log throughput "\"result\": $(cat $W/throughput.json 2>/dev/null || echo null)"
LEFT=$(( BUDGET - ($(date +%s) - T0) - 300 ))
if [ $LEFT -gt 600 ]; then
  timeout $LEFT python3 $J/direct_arm.py --challenges $J/eval_challenges.json --targets $J/panel_v60.json --out $W/direct \
    --base-url http://127.0.0.1:8080 --model dots3 --effort xhigh --max-tokens 32768 --attempts 1 --concurrency $SLOTS \
    --context-tokens $CTX_PER_SLOT --seed-base 20261031 --template $J/arcprize_system_prompt.txt --save-traces > $W/direct.log 2>&1
  log panel_done "\"left_s\": $LEFT, \"records\": $(cat $W/direct/records.jsonl 2>/dev/null | wc -l)"
fi
kill $SP; log end
