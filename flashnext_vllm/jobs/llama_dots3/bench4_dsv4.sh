#!/bin/bash
# DeepSeek V4 Flash 0731, public REAP keep-128-of-256 (50 %) Q2 GGUF (sleepyeldrazi, 47 GiB, single file) on 4x L4 with the
# llama.cpp patches from bench3 (wide-head FA gate + fold-heads MQA decode; llama.cpp's deepseek4 shares the k_dsa_iswa cache
# path with dots3note), 10-26 20:30 CT (Jack: "did you queue any benchmark for deepseek? I would just prune at 50% to start").
# Same measurements as bench3: decode-scaling matrix at 2k/8k for 1/8/24 slots, then the 24-request ARC-prompt throughput.
# No prune step: the GGUF is already pruned (chat-calibrated REAP, fine for a speed number; accuracy is the GH200's job).
set -u
J=/kaggle/input/job; W=/kaggle/working; T=/tmp/llm; mkdir -p $T $W
REPO=${DSV4_REPO:-sleepyeldrazi/deepseek-v4-flash-reap-k128-Q2-GGUF}; PATTERN=${DSV4_PATTERN:-*.gguf}; T0=$(date +%s)
log(){ echo "{\"t\": $(( $(date +%s) - T0 )), \"event\": \"$1\"${2:+, $2}}" | tee -a $W/events.jsonl; }
{ nvidia-smi; df -h / /tmp; free -g; nproc; } > $W/facts.txt 2>&1
log start "\"repo\": \"$REPO\""
BIN=$W/llama_build/bin
if [ ! -x $BIN/llama-batched-bench ]; then
  NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1)
  rm -rf $T/llama.cpp && git clone -q --depth 1 --branch b11899 https://github.com/ggml-org/llama.cpp $T/llama.cpp
  git -C $T/llama.cpp apply $J/llama_graph_dots3.patch && log graph_patch || { log graph_patch_failed; exit 1; }
  cmake -S $T/llama.cpp -B $W/llama_build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=$NVCC \
    -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release > $W/build.log 2>&1 \
    && cmake --build $W/llama_build --target llama-server llama-bench llama-batched-bench -j $(nproc) >> $W/build.log 2>&1
  [ -x $BIN/llama-server ] || { log build_failed; tail -30 $W/build.log; exit 1; }
fi
log built
python3 -m pip install -q huggingface_hub hf_transfer >/dev/null 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', allow_patterns=['$PATTERN', '*.json'], local_dir='/tmp/llm/gguf', max_workers=16)
print('DOWNLOAD_OK')" > $W/download.log 2>&1
grep -q DOWNLOAD_OK $W/download.log || { log download_failed; tail -3 $W/download.log; exit 1; }
P=$(ls -S $T/gguf/*.gguf $T/gguf/*/*.gguf 2>/dev/null | head -1); [ -s "$P" ] || { log no_gguf; ls -R $T/gguf | head; exit 1; }
log downloaded "\"gb\": $(du -sb $P | awk '{printf "%.1f", $1/1e9}'), \"file\": \"$(basename $P)\""
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}
# architecture / head facts for the record (does the wide-head gate or the fold path apply?)
timeout 600 $BIN/llama-bench -m $P -ngl 999 -sm layer -fa 1 -p 512 -n 32 -b 2048 -ub 512 > $W/llama_bench_probe.txt 2>&1; log probe "\"rc\": $?"
grep -iE "arch|n_head|n_embd_head|n_expert|n_swa|model type|load_tensors" $W/llama_bench_probe.txt | head -12 > $W/arch_facts.txt
bench(){ tag=$1; npp=$2; npl=$3; shift 3
  timeout 900 $BIN/llama-batched-bench -m $P -ngl 999 -sm layer -ctk f16 -ctv f16 -c $(( (npp + 300) * $(echo $npl | tr ',' '\n' | sort -n | tail -1) )) \
    -npp $npp -ntg 64 -npl $npl -b 2048 -ub 512 "$@" > $W/bb_$tag.txt 2>&1; rc=$?
  log bench "\"tag\": \"$tag\", \"rc\": $rc, \"rows\": \"$(grep -E '^\|\s+[0-9]' $W/bb_$tag.txt | awk -F'|' '{printf "%sB%s tg%s pp%s", (NR>1?"; ":""), $4, $9, $7}' | tr -s ' ')\""
  [ $rc -ne 0 ] && grep -iE "error|abort|assert|unsupported" $W/bb_$tag.txt | head -3 | sed 's/^/  /'
}
bench dsv4_fa_on_2k 2048 1,8,24 -fa on
bench dsv4_fa_on_8k 8192 1,8,24 -fa on
bench dsv4_fa_off_2k 2048 1,24 -fa off
# 24-slot server throughput on real ARC prompts
$BIN/llama-server -m $P -ngl 999 -sm layer -c $(( 24 * 40960 )) -np 24 -fa on -ctk f16 -ctv f16 --jinja --reasoning-format deepseek -b 2048 -ub 512 --host 127.0.0.1 --port 8080 --no-webui > $W/llama_server.log 2>&1 &
SP=$!; for i in $(seq 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
curl -sf http://127.0.0.1:8080/health >/dev/null && { log server_ready; timeout 2400 python3 $J/throughput.py --base http://127.0.0.1:8080 --challenges $J/eval_challenges.json --n 24 --gen 2048 --out $W/throughput.json > $W/throughput.log 2>&1; log throughput "\"result\": $(cat $W/throughput.json 2>/dev/null || echo null)"; } || { log server_failed; tail -5 $W/llama_server.log; }
kill $SP 2>/dev/null; log end
