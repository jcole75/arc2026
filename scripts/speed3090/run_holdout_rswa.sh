#!/bin/bash
# Holdout30 quality run for an R-SWA config on the 3090 (direct phase: ARC Prize prompt, xhigh, 1 attempt, 120k cap).
# usage: run_holdout_rswa.sh <run_name> <model_dir> <streams>
set -u
NAME=$1; MODEL=$2; STREAMS=${3:-6}
R=/media/jcole75/8T/arc2026-runs/speed3090_20261004/$NAME; OUT=$R/direct
cd /home/jcole75/arc2026
ARC_PTH_ALIGN16=1 ARC_EMBED_UVA=1 ARC_MTP_SHARE_HEADS=1 nohup scripts/speed3090/serve.sh $NAME $MODEL \
  --quantization compressed-tensors --max-model-len 131072 --max-num-seqs $STREAMS --max-num-batched-tokens 1024 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --no-enable-prefix-caching \
  --attention-backend TRITON_ATTN --kv-cache-dtype int8_per_token_head --mamba-ssm-cache-dtype float16 \
  --kv-cache-memory-bytes ${KV_BYTES:-5368709120} > /dev/null 2>&1 &
sleep 8
until grep -qE "Application startup complete|EngineCore failed|Error" $R/server.log; do sleep 3; done
grep -q "Application startup complete" $R/server.log || { echo SERVER_FAILED; exit 1; }
mkdir -p $OUT
/home/jcole75/vllm030-3090-env/bin/python scripts/direct_arm.py \
  --challenges dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json \
  --out $OUT --base-url http://127.0.0.1:18090 --model q27 --effort xhigh --max-tokens 120000 --attempts 1 \
  --concurrency $STREAMS --template scripts/arcprize_system_prompt.txt > $OUT/direct.log 2>&1
echo HOLDOUT_DONE $(date +%T) >> $OUT/direct.log
