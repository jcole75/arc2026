#!/bin/bash
# 3090 queue 2 (2026-10-05): after queue_after_quality ends, speed of splice E (NVFP4 except AutoRound 4-bit linear-attention projections)
# with the lossless settings, same tests as V2b (2 x 48k, and the most 44k streams that fit).
set -u
cd /home/jcole75/arc2026
R=/media/jcole75/8T/arc2026-runs/speed3090_20261004; LOG=$R/queue_after_quality.log; PY=/home/jcole75/vllm030-3090-env/bin/python
until grep -q QUEUE_DONE $LOG 2>/dev/null; do sleep 60; done
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
nohup scripts/speed3090/serve.sh v8_spliceE /home/jcole75/models/Qwen3.8-27B-splice-E-nvfp4-ARlinattn \
  --quantization compressed-tensors --linear-backend marlin --max-num-batched-tokens 1024 --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float16 --max-model-len 131072 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --kv-cache-dtype fp8 --attention-backend FLASHINFER \
  --kv-cache-memory-bytes ${KV_BYTES:-3758096384} > /dev/null 2>&1 &
L=$R/v8_spliceE/server.log; sleep 8
until grep -qE "Application startup complete|EngineCore failed|Error" $L 2>/dev/null; do sleep 3; done
if grep -q "Application startup complete" $L; then
  echo "spliceE $(grep -o 'GPU KV cache size.*' $L | head -1)" >> $LOG
  for D in 48000,48000 40000,40000; do
    $PY scripts/speed3090/bench_longctx.py --traces $R/traces_v2.jsonl --out $R/results.jsonl --depths $D --gen 1024 \
      --label "V8 splice E (NVFP4 + AR linear attn) fp8kv mtp2 | $D" 2>&1 | tail -1 >> $LOG
  done
else
  echo "spliceE FAILED to start: $(grep -m2 -E 'Error' $L | cut -c1-300)" >> $LOG
fi
pkill -f "[v]llm030-3090-env/bin/vllm"
echo "$(date +%T) QUEUE2_DONE" >> $LOG
