#!/bin/bash
# Find what grows with depth in R-SWA decode (3090 speed study, 2026-10-05): run the R-SWA 4k-window server under an
# nsys interactive session, start 7 natural streams, capture 6 s of GPU kernels shallow (~2 min in) and deep (~16 min
# in), then compare per-kernel totals. usage: profile_rswa_depth.sh
set -u
R=/media/jcole75/8T/arc2026-runs/speed3090_20261004/prof_rswa4096; mkdir -p $R
cd /home/jcole75/arc2026
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
nsys launch --session-new=rswaprof --trace=cuda,nvtx --cuda-graph-trace=node --trace-fork-before-exec=true \
  scripts/speed3090/serve.sh prof_rswa4096 /home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8-rswa4096 \
  --quantization compressed-tensors --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 1024 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --no-enable-prefix-caching \
  --attention-backend TRITON_ATTN --kv-cache-dtype int8_per_token_head --mamba-ssm-cache-dtype float16 \
  --gpu-memory-utilization 0.955 > $R/nsys_launch.log 2>&1 &
until curl -sf http://127.0.0.1:18090/health >/dev/null; do sleep 5; done
/home/jcole75/vllm030-3090-env/bin/python scripts/speed3090/bench_longctx.py --natural \
  --traces /media/jcole75/8T/arc2026-runs/speed3090_20261004/traces_v2.jsonl --depths 0,0,0,0,0,0,0 --gen 24576 \
  --out $R/bench.jsonl --label prof > $R/bench.log 2>&1 &
sleep 150; nsys start --session=rswaprof -o $R/shallow; sleep 6; nsys stop --session=rswaprof
sleep 800; nsys start --session=rswaprof -o $R/deep; sleep 6; nsys stop --session=rswaprof
for x in shallow deep; do nsys stats --report cuda_gpu_kern_sum --format csv -o $R/$x $R/$x.nsys-rep > /dev/null 2>&1; done
echo PROFILE_DONE
