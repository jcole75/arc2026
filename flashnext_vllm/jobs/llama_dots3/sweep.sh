#!/bin/bash
# dots3 llama.cpp split/slot sweep on 4x L4 (10-26 research dive 10:51 P1/P2): llama-batched-bench on bartowski IQ2_XXS,
# unpruned (keep256) and pruned to keep128 with gguf_prune_experts.py (bias-ranked mask), under -sm layer and -sm tensor.
# Question: does tensor split run dots3note on 4 GPUs (SHM, no P2P), and does keep128 reach the ~270-380 tok/s
# break-even vs FN at 32-56 slots? Results: /kaggle/working/bench_*.txt, events.jsonl.
set -u
J=/kaggle/input/job; W=/kaggle/working; T=/tmp/llm; mkdir -p $T $W; T0=$(date +%s)
log(){ echo "{\"t\": $(( $(date +%s) - T0 )), \"event\": \"$1\"${2:+, $2}}" | tee -a $W/events.jsonl; }
BIN=$W/llama_build/bin
if [ ! -x $BIN/llama-batched-bench ]; then
  NVCC=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | head -1)
  rm -rf $T/llama.cpp && git clone -q --depth 1 --branch b11899 https://github.com/ggml-org/llama.cpp $T/llama.cpp
  cmake -S $T/llama.cpp -B $W/llama_build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER=$NVCC \
    -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release > $W/build.log 2>&1 \
    && cmake --build $W/llama_build --target llama-batched-bench llama-server -j $(nproc) >> $W/build.log 2>&1
  [ -x $BIN/llama-batched-bench ] || { log build_failed; tail -30 $W/build.log; exit 1; }
fi
log built
python3 -m pip install -q huggingface_hub hf_transfer gguf==0.17.1 numpy >/dev/null 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('bartowski/dots-studio_dots3-note-prev-GGUF', allow_patterns=['*IQ2_XXS*'], local_dir='/tmp/llm/gguf', max_workers=16)
print('DOWNLOAD_OK')" > $W/download.log 2>&1
grep -q DOWNLOAD_OK $W/download.log || { log download_failed; exit 1; }
M=$(ls $T/gguf/*/*IQ2_XXS-00001-of-*.gguf); log downloaded
export LD_LIBRARY_PATH=$BIN:${LD_LIBRARY_PATH:-}
bench(){ # $1 model, $2 split mode, $3 slot list, $4 tag
  timeout 1500 $BIN/llama-batched-bench -m $1 -ngl 999 -sm $2 -fa on -ctk q8_0 -ctv q8_0 -c $(( 13000 * $(echo $3 | tr ',' '\n' | sort -n | tail -1) )) \
    -npp 12000 -ntg 256 -npl $3 -b 2048 -ub 512 > $W/bench_$4.txt 2>&1; rc=$?
  grep -E "KV buffer|CUDA[0-9] (model|compute)" $W/bench_$4.txt | head -12 > $W/mem_$4.txt
  log bench "\"tag\": \"$4\", \"rc\": $rc, \"rows\": $(grep -c '^|' $W/bench_$4.txt)"
}
bench $M layer 1,4,8,12 keep256_layer
bench $M tensor 1,4,8,12 keep256_tensor
python3 $J/gguf_prune_experts.py $M $T/keep128.gguf --keep 128 > $W/prune128.log 2>&1 || { log prune_failed; tail -5 $W/prune128.log; }
rm -f $T/gguf/*/*IQ2_XXS-*.gguf   # free disk; keep128 only from here
[ -f $T/keep128.gguf ] && { log pruned "\"gb\": $(du -sb $T/keep128.gguf | awk '{printf "%.1f", $1/1e9}')"
  bench $T/keep128.gguf layer 8,32,56 keep128_layer
  bench $T/keep128.gguf tensor 8,32,56 keep128_tensor; }
log end
