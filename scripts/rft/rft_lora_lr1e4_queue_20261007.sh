#!/bin/bash
# RFT LoRA (retrain at lr 1e-4: lr 1e-5 moved held-out loss only 0.6445 -> 0.6435) on the 27B's own correct xhigh traces (ARC-AGI-2 training tasks; 684 rows ≤32k tokens), served dynamically
# on the NVFP4 base with vLLM --enable-lora (merging into BF16 rounds ~93% of a small LoRA delta away; audit 08-29).
# 0) probe NVFP4 + null adapter (with MTP, else without)  1) train  2) rename keys for vLLM  3) eval on all 120 public
# eval tasks, attempt 1, model sampling; baselines = existing NVFP4 model-sampling arms (holdout30 + eval90).
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm
W=$A/runs/rft_lora_r32_lr1e4_20261007; mkdir -p $W; PY=$A/qwen35_27b_train/venv/bin/python; LOG=$W/queue.log
BASE=$A/models/Qwen3.8-27B-1d4bf0f2-20260829; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
# (concise arm already finished; starts immediately)
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then exit 0; fi
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START rft_lora_r32_lr1e4_20261007 (probe, train ~6 h, NVFP4+LoRA eval ~5 h)" >> $SCHED
exec 9>/home/ubuntu/gh200_gpu.lock; flock -w 900 9 || { echo "lock busy" >> $LOG; exit 1; }
serve() {  # $1 adapter dir, $2 "mtp"|"nomtp"; returns 0 when a LoRA request succeeds
  sudo -n docker rm -f rft-serve >/dev/null 2>&1
  SPEC=(); [ "$2" = mtp ] && SPEC=(--speculative-config '{"method":"mtp","num_speculative_tokens":2}')
  sudo -n docker run -d --name rft-serve --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $A:$A -v $NV:/models/current:ro \
    -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm vllm/vllm-openai:v0.29.0 --model /models/current --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 38654705664 --max-num-batched-tokens 32768 \
    --max-num-seqs 16 --reasoning-parser qwen3 --quantization compressed-tensors --enable-lora --max-lora-rank 32 \
    --lora-modules rft=$1 "${SPEC[@]}" > $W/serve_$2.start 2>&1
  T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    [ $(( $(date +%s) - T0 )) -gt 1800 ] && return 1; sudo -n docker ps -q -f name=rft-serve | grep -q . || return 1; done
  curl -sf http://127.0.0.1:18081/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"rft","messages":[{"role":"user","content":"Say OK."}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}' > $W/probe_$2.json
}
$PY $D/rft/make_null_adapter.py --base $BASE --out $W/null_adapter >> $LOG 2>&1
MODE=none
if [ -s $W/probe_mtp.json ]; then MODE=mtp  # probe already passed on an earlier launch
else
  if serve $W/null_adapter mtp; then MODE=mtp; elif serve $W/null_adapter nomtp; then MODE=nomtp; fi
  sudo -n docker logs rft-serve > $W/probe_server.log 2>&1; sudo -n docker rm -f rft-serve >/dev/null 2>&1
fi
echo "probe mode=$MODE" >> $LOG
[ $MODE = none ] && { echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: ABORT rft_lora_r32 (NVFP4+LoRA does not serve; see $W)" >> $SCHED; exit 1; }
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $D/rft/train_trace_lora.py --ce-chunk 1024 --offload-activations --model $BASE --rows $A/runs/rft_sft_data_20261007/rows_32k.jsonl --out $W --lr 1e-4 \
  --epochs 2 --r 32 --alpha 64 --grad-accum 8 --max-len 32768 --eval-rows 24 --save-every 40 > $W/train.out 2>&1 || { echo "train failed" >> $LOG; exit 1; }
$PY $D/rft/rename_adapter_for_vllm.py --adapter $W/final --out $W/final_vllm >> $LOG 2>&1 || exit 1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: rft_lora_r32 trained; eval NVFP4+LoRA ($MODE)" >> $SCHED
NAME=direct_xhigh_a1_eval120_nvfp4_rftr32lr1e4_${MODE}_gh200_20261007; OUT=$A/runs/$NAME; mkdir -p $OUT
serve $W/final_vllm $MODE || { echo "eval serve failed" >> $LOG; exit 1; }
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model rft \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
  --deadline-seconds 46800 --save-traces > $OUT/direct.log 2>&1
sudo -n docker logs rft-serve > $OUT/server.log 2>&1; sudo -n docker rm -f rft-serve >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH rft_lora_r32_lr1e4_20261007" >> $SCHED
