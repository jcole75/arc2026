#!/bin/bash
# Torch-profiler version of the R-SWA depth profile (nsys missed the engine-core child): profile 30 engine
# iterations shallow (~2.5 min into 7 natural streams) and deep (~14 min), then compare kernel totals.
set -u
R=/media/jcole75/8T/arc2026-runs/speed3090_20261004/prof_torch_rswa4096; mkdir -p $R/shallow $R/deep
cd /home/jcole75/arc2026
start_server() {
  ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1 nohup scripts/speed3090/serve.sh prof_torch_rswa4096 \
    /home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8-rswa4096 \
    --quantization compressed-tensors --max-model-len 65536 --max-num-seqs 8 --max-num-batched-tokens 1024 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --no-enable-prefix-caching \
    --attention-backend TRITON_ATTN --kv-cache-dtype int8_per_token_head --mamba-ssm-cache-dtype float16 \
    --gpu-memory-utilization 0.955 \
    --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$1\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":false,\"max_iterations\":30}" \
    > /dev/null 2>&1 &
  until curl -sf http://127.0.0.1:18090/health >/dev/null; do sleep 5; done
}
start_server $R/shallow
/home/jcole75/vllm030-3090-env/bin/python scripts/speed3090/bench_longctx.py --natural \
  --traces /media/jcole75/8T/arc2026-runs/speed3090_20261004/traces_v2.jsonl --depths 0,0,0,0,0,0,0 --gen 20480 \
  --out $R/bench.jsonl --label prof > $R/bench.log 2>&1 &
sleep 150; curl -s -X POST http://127.0.0.1:18090/start_profile; sleep 20; curl -s -X POST http://127.0.0.1:18090/stop_profile
echo "shallow done $(date +%T)"
sleep 600; echo "deep start $(date +%T)"
# the profiler dir is fixed per server; move the shallow trace aside and reuse the same dir
mkdir -p $R/shallow_saved; mv $R/shallow/* $R/shallow_saved/ 2>/dev/null
curl -s -X POST http://127.0.0.1:18090/start_profile; sleep 20; curl -s -X POST http://127.0.0.1:18090/stop_profile
echo PROFILE_DONE $(date +%T)
