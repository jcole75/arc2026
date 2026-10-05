#!/bin/bash
# FastMTP fine-tune of the Qwen3.8-27B MTP head on our own ARC xhigh traces (GH200), then splice into NVFP4.
# Hidden states come from the NVFP4 model we serve (vLLM 0.29 extract_hidden_states); training loads the BF16
# verifier for embeddings/lm_head/initial MTP weights. Runs after the DeepConf arm, under the GPU lock.
set -euo pipefail
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/speculators_venv/bin; W=$A/runs/fastmtp_20261005; mkdir -p $W
BF16=$A/models/Qwen3.8-27B-1d4bf0f2-20260829
NVFP4=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
TRACES=${TRACES:-$A/runs/direct_xhigh_uncapped_a2_seed5_logprobs_gh200_20261005/traces}
LOG=$W/pipeline.log; exec >> $LOG 2>&1
until grep -q DEEPCONF_DONE $D/deepconf_queue.log 2>/dev/null; do sleep 60; done
if grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; then echo "ARC-3 claimed; skip"; exit 0; fi
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START fastmtp_20261005 (~3.5 h; extraction, training, 4 acceptance arms)" >> $SCHED
exec 9>/home/ubuntu/gh200_gpu.lock; flock -w 900 9
echo "== convert $(date)"; $V/python $D/fastmtp/traces_to_jsonl.py --tokenizer $BF16 --traces $TRACES --out $W/rows.jsonl --max-len 16384 --window 8192
echo "== prepare $(date)"; $V/speculators prepare-data --model $BF16 --data $W/rows.jsonl --output $W/prep --seq-length 16384 --overwrite
echo "== hidden states $(date)"
sudo -n rm -rf $W/hs_raw $W/hs
sudo docker rm -f fastmtp-hs >/dev/null 2>&1 || true
SPEC='{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[64]}}}'
KVT="{\"kv_connector\":\"ExampleHiddenStatesConnector\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":{\"shared_storage_path\":\"$W/hs_raw\"}}"
sudo docker run -d --name fastmtp-hs --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $A:$A -v $NVFP4:/models/current:ro \
  vllm/vllm-openai:v0.29.0 --model /models/current --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18082 \
  --max-model-len 17000 --quantization compressed-tensors --gpu-memory-utilization 0.85 --max-num-seqs 8 \
  --speculative-config "$SPEC" --kv-transfer-config "$KVT"
T0=$(date +%s); until curl -sf http://127.0.0.1:18082/health >/dev/null; do sleep 10; [ $(( $(date +%s) - T0 )) -gt 1800 ] && { sudo docker logs fastmtp-hs 2>&1 | tail -30; exit 1; }; done
# vLLM runs as root inside docker and writes root-owned hidden-state and lock files; the client must open them RW.
sudo -n $V/speculators generate-offline-data --preprocessed-data $W/prep --endpoint http://127.0.0.1:18082/v1 --output $W/hs \
  --concurrency 8 --request-timeout 900 --validate-outputs --max-consecutive-errors 5
sudo docker rm -f fastmtp-hs >/dev/null
sudo -n chown -R "$(id -u):$(id -g)" $W/hs $W/hs_raw
echo "== train $(date)"
$V/python -m speculators.train --verifier-name-or-path $BF16 --data-path $W/prep --hidden-states-path $W/hs \
  --save-path $W/ckpt --speculator-type mtp --num-speculative-steps 3 --target-layer-ids 64 --step-weight-beta 0.6 \
  --epochs 2 --optimizer adamw --lr 2e-5 --total-seq-len 16384 --loss-implementation fused --on-missing raise
echo "== stitch + splice $(date)"
$V/speculators stitch-mtp $W/ckpt/checkpoint_best $BF16 --output-path $W/stitched
$V/python $D/fastmtp/splice_mtp.py --source $W/stitched --target $NVFP4 --out $A/models/Qwen3.8-27B-NVFP4-ftmtp-20261005
echo "== acceptance eval $(date)"
# Held-out acceptance: 24 ARC-AGI-2 training tasks, xhigh, c16, same seeds; 20 min per arm; server metrics decide.
EV=$D/fastmtp/eval24_arc2_training.json
for MODEL in orig ft; do for K in 2 3; do
  P=$NVFP4; [ $MODEL = ft ] && P=$A/models/Qwen3.8-27B-NVFP4-ftmtp-20261005
  N=accept_${MODEL}_mtp$K; sudo docker rm -f fastmtp-eval >/dev/null 2>&1 || true
  sudo docker run -d --name fastmtp-eval --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $A:$A -v $P:/models/current:ro \
    -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm vllm/vllm-openai:v0.29.0 --model /models/current --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18083 --max-model-len 131072 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 \
    --max-num-seqs 16 --reasoning-parser qwen3 --generation-config vllm --quantization compressed-tensors \
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}" >/dev/null
  T0=$(date +%s); until curl -sf http://127.0.0.1:18083/health >/dev/null; do sleep 10; [ $(( $(date +%s) - T0 )) -gt 1800 ] && break; done
  timeout 1200 python3 $D/direct_arm.py --challenges $EV --out $W/$N --base-url http://127.0.0.1:18083 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 98304 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt > $W/$N.client.log 2>&1 || true
  sudo docker logs fastmtp-eval > $W/$N.server.log 2>&1; sudo docker rm -f fastmtp-eval >/dev/null
  python3 - $W/$N.server.log $K <<'PY'
import re, sys
acc = dr = 0
for l in open(sys.argv[1]):
    m = re.search(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens", l)
    if m: acc += int(m.group(1)); dr += int(m.group(2))
k = int(sys.argv[2]); print(sys.argv[1].split("/")[-1], "accepted", acc, "drafted", dr, "mean acceptance length", round(1 + k * acc / max(dr, 1), 3))
PY
done; done
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH fastmtp_20261005" >> $SCHED
echo FASTMTP_DONE
