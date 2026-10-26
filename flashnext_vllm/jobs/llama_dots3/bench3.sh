#!/bin/bash
# dots3 REAP96 IQ2_XXS on 4x L4 with BOTH llama.cpp patches (wide-head FA gate + fold-heads MQA decode, 10-26 18:20 CT):
# decode-scaling matrix at 2k/8k for 1/8/24 slots, then a 24-slot ARC-prompt throughput. Original reap.sh header follows.
# (Jack 10-26 ~11:55 CT: "apply the reap mask to the q2 and run on l4",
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
if [ ! -x $BIN/llama-batched-bench ]; then
  NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1)
  rm -rf $T/llama.cpp && git clone -q --depth 1 --branch b11899 https://github.com/ggml-org/llama.cpp $T/llama.cpp
  # dots3's 33 SWA layers run absorbed MLA at D_K 1088 / D_V 1024; CUDA flash attention has no kernel above 576, so with
  # -fa on the scheduler silently put every SWA attention on the CPU (prefill 40-90 tok/s, GPUs idle). Use the plain
  # mul_mat + soft_max path for heads wider than 576 (SWA n_kv is <= window + ubatch, so the KQ buffer stays small);
  # the 13 DSA layers (576/512) keep flash attention.
  git -C $T/llama.cpp apply $J/llama_graph_dots3.patch && log graph_patch || { log graph_patch_failed; exit 1; }
  cmake -S $T/llama.cpp -B $W/llama_build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=$NVCC \
    -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release > $W/build.log 2>&1 \
    && cmake --build $W/llama_build --target llama-server llama-bench llama-batched-bench -j $(nproc) >> $W/build.log 2>&1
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
bench(){ tag=$1; npp=$2; npl=$3; shift 3
  timeout 900 $BIN/llama-batched-bench -m $P -ngl 999 -sm layer -ctk f16 -ctv f16 -c $(( (npp + 300) * $(echo $npl | tr ',' '\n' | sort -n | tail -1) )) \
    -npp $npp -ntg 64 -npl $npl -b 2048 -ub 512 "$@" > $W/bb_$tag.txt 2>&1; rc=$?
  log bench "\"tag\": \"$tag\", \"rc\": $rc, \"rows\": \"$(grep -E '^\|\s+[0-9]' $W/bb_$tag.txt | awk -F'|' '{printf "%sB%s tg%s pp%s", (NR>1?"; ":""), $4, $9, $7}' | tr -s ' ')\""
}
bench fold_fa_on_2k 2048 1,8,24 -fa on
bench fold_fa_on_8k 8192 1,8,24 -fa on
# 24-slot server throughput on real ARC prompts (the number that decides L4)
$BIN/llama-server -m $P -ngl 999 -sm layer -c $(( 24 * 40960 )) -np 24 -fa on -ctk f16 -ctv f16 --jinja --reasoning-format deepseek -b 2048 -ub 512 --host 127.0.0.1 --port 8080 --no-webui > $W/llama_server.log 2>&1 &
SP=$!; for i in $(seq 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
curl -sf http://127.0.0.1:8080/health >/dev/null && { log server_ready; timeout 2400 python3 $J/throughput.py --base http://127.0.0.1:8080 --challenges $J/eval_challenges.json --n 24 --gen 2048 --out $W/throughput.json > $W/throughput.log 2>&1; log throughput "\"result\": $(cat $W/throughput.json 2>/dev/null || echo null)"; } || log server_failed
kill $SP 2>/dev/null; log end
