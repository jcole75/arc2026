#!/bin/bash
# Null-adapter serving test (10-12): all three trained LoRAs lost ~13-17 eval120 solves, including a control trained on
# the 27B's own correct traces. This serves the C1f adapter with every lora_B zeroed (mathematically a no-op) through
# NVFP4 + --enable-lora + MTP-2, on the 86 half-panel outputs C1d/C1e/C1f were judged on. A loss here => vLLM's LoRA
# serving path is at fault; no loss => trained deltas do not transfer bf16 -> NVFP4. Preemptible; usage:
#   null_lora_halfpanel_gh200_20261012.sh <HH:MM CT hard stop> [targets.json]   (resume by passing remaining targets)
set -u
STOPHM=${1:-18:08}; D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4; L=$A/models/null_lora_r16_from_c1f
TG=${2:-$L/half_panel_targets.json}
NAME=null_lora_r16_halfpanel86_eval120_gh200_20261012; OUT=$A/runs/$NAME/part_$(date +%H%M); mkdir -p $OUT
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
until [ "$(stat -c %s $L/adapter_model.safetensors)" = 435280496 ]; do sleep 20; done
until ! nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; do sleep 60; done
claimed && exit 0
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
HARD=$(TZ=America/Chicago date -d "$( [ "${STOPHM#*:}" != "$STOPHM" ] && [ "${STOPHM% *}" = "$STOPHM" ] && echo "today $STOPHM" || echo "$STOPHM")" +%s)
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (null LoRA serving test, preemptible, hard stop $STOPHM CT; container memhole)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
  -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $NV --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}' \
  --enable-lora --max-lora-rank 16 --lora-modules opsd=$L" > /dev/null
T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
    sudo -n docker logs memhole > $OUT/server_fail.log 2>&1; sudo -n docker rm -f memhole; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
curl -s http://127.0.0.1:18081/v1/models > $OUT/models.json
python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --targets $TG --out $OUT --base-url http://127.0.0.1:18081 --model opsd \
  --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt --save-traces > $OUT/direct.log 2>&1 & CP=$!
while kill -0 $CP 2>/dev/null; do
  if claimed; then kill $CP; echo "stopped for ARC-3 claim at $(TZ=America/Chicago date +%H:%M)" >> $OUT/direct.log; break; fi
  if [ $(date +%s) -ge $HARD ]; then kill $CP; echo "stopped at the $STOPHM CT hard limit" >> $OUT/direct.log; break; fi
  sleep 20
done
wait $CP 2>/dev/null
sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME (part $(basename $OUT))" >> $SCHED
