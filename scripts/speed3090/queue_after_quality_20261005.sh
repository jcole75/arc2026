#!/bin/bash
# 3090 follow-on queue (2026-10-05): starts when the R-SWA holdout30 quality run (q3) finishes.
# 1) exactness of the one-block 3D verify kernel (patch 7+10) vs fp32; 2) lossless V2b + block verification;
# 3) R-SWA V5 + 3D verify kernel (only if 1 passed); 4) R-SWA with --max-model-len 262144 (patch 11) start-up check.
set -u
cd /home/jcole75/arc2026
R=/media/jcole75/8T/arc2026-runs/speed3090_20261004; LOG=$R/queue_after_quality.log; PY=/home/jcole75/vllm030-3090-env/bin/python
TR=$R/traces_v2.jsonl; M=/home/jcole75/models
export LD_LIBRARY_PATH=/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages/nvidia/cu13/lib TRITON_CACHE_DIR=/media/jcole75/8T/arc2026-cache/vllm030-3090/triton
until grep -q HOLDOUT_DONE $R/q3_rswa8192_int8a16_fixed_holdout30/direct/direct.log 2>/dev/null; do sleep 60; done
pkill -f "[v]llm030-3090-env/bin/vllm"; sleep 8
echo "$(date +%T) start" >> $LOG
stop() { pkill -f "[v]llm030-3090-env/bin/vllm"; sleep 8; }
up() { local L=$R/$1/server.log; sleep 8; until grep -qE "Application startup complete|EngineCore failed|Error" $L 2>/dev/null; do sleep 3; done
       grep -q "Application startup complete" $L; }
bench() { $PY scripts/speed3090/bench_longctx.py --traces $TR --out $R/results.jsonl "$@" 2>&1 | tail -1 >> $LOG; }
COMMON=(--quantization compressed-tensors --max-num-batched-tokens 1024 --no-enable-prefix-caching --mamba-ssm-cache-dtype float16)

# 1) kernel exactness
ARC_TRITON_3D_MAXQ=4 $PY scripts/speed3090/check_rswa_kernel.py 2>&1 | grep depth > $R/check_3d_oneblock.txt
cat $R/check_3d_oneblock.txt >> $LOG
THREED_OK=$(awk '/rswa=True  3D/ {split($0,a,"max\\|err\\| "); split(a[2],b," "); if (b[1]+0 > 1e-3) bad=1} END {print bad ? 0 : 1}' $R/check_3d_oneblock.txt)
echo "3D one-block exact: $THREED_OK" >> $LOG

# 2) lossless + block verification
export ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1
nohup scripts/speed3090/serve.sh v2c_block $M/Qwen3.8-27B-W4A16-AR-lmh8 "${COMMON[@]}" --max-model-len 131072 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"rejection_sample_method":"block"}' \
  --kv-cache-dtype fp8 --attention-backend FLASHINFER --kv-cache-memory-bytes 5905580032 > /dev/null 2>&1 &
if up v2c_block; then
  bench --depths 48000,48000 --gen 1024 --label "V2c lossless + block verification | 2x48k"
  bench --depths 44000,44000,44000 --gen 1024 --label "V2c lossless + block verification | 3x44k"
fi; stop
# same config without block verification, same boot recipe, as the paired control
nohup scripts/speed3090/serve.sh v2b_ctrl $M/Qwen3.8-27B-W4A16-AR-lmh8 "${COMMON[@]}" --max-model-len 131072 --max-num-seqs 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-cache-dtype fp8 --attention-backend FLASHINFER --kv-cache-memory-bytes 5905580032 > /dev/null 2>&1 &
if up v2b_ctrl; then
  bench --depths 48000,48000 --gen 1024 --label "V2b control (pinned KV) | 2x48k"
  bench --depths 44000,44000,44000 --gen 1024 --label "V2b control (pinned KV) | 3x44k"
fi; stop

# 3) R-SWA + 3D verify kernel (natural 7 x 12k: past the 4k window + prefix, so the plateau is measured)
export ARC_PTH_ALIGN16=1
if [ "$THREED_OK" = 1 ]; then
  ARC_TRITON_3D_MAXQ=4 nohup scripts/speed3090/serve.sh v6_rswa_3d $M/Qwen3.8-27B-W4A16-AR-lmh8-rswa4096 "${COMMON[@]}" \
    --max-model-len 65536 --max-num-seqs 7 --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
    --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN --kv-cache-memory-bytes 5905580032 > /dev/null 2>&1 &
  up v6_rswa_3d && bench --natural --depths 0,0,0,0,0,0,0 --gen 12288 --label "V6 rswa4096 + 3D verify | natural 7x12k"
  stop
fi
nohup scripts/speed3090/serve.sh v5b_rswa_ctrl $M/Qwen3.8-27B-W4A16-AR-lmh8-rswa4096 "${COMMON[@]}" \
  --max-model-len 65536 --max-num-seqs 7 --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN --kv-cache-memory-bytes 5905580032 > /dev/null 2>&1 &
up v5b_rswa_ctrl && bench --natural --depths 0,0,0,0,0,0,0 --gen 12288 --label "V5b rswa4096 control (pinned KV) | natural 7x12k"
stop

# 4) uncapped R-SWA start-up (patch 11)
ARC_RSWA_PREFIX_CAP=16384 nohup scripts/speed3090/serve.sh v7_rswa_262k $M/Qwen3.8-27B-W4A16-AR-lmh8-rswa8192 "${COMMON[@]}" \
  --max-model-len 262144 --max-num-seqs 6 --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN --kv-cache-memory-bytes 5905580032 > /dev/null 2>&1 &
if up v7_rswa_262k; then echo "262k R-SWA start-up OK: $(grep -o 'GPU KV cache size.*' $R/v7_rswa_262k/server.log | head -1)" >> $LOG
else echo "262k R-SWA start-up FAILED" >> $LOG; fi
stop
echo "$(date +%T) QUEUE_DONE" >> $LOG
