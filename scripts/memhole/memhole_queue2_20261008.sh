#!/bin/bash
# Memory-hole (R-SWA + primacy head) on the GH200 with the Kaggle NVFP4 weights, for the "local jupyter notebook" session.
# vLLM 0.30.0 image + patch_vllm030.py (patches 3-11) + patch_rswa_head.py; Triton attention; MTP-2; prefix caching off;
# fp32 SSM state; Kaggle sampling. 120 public eval tasks, attempt 1 (172 outputs). Arms: (a) W16k/K8k with a single-request
# KV-plateau check first, (b) W24k/K0 (matched visible budget), (d) full attention on the same image/backend (control vs
# the v0.29/FlashInfer 61/172 baseline), (c) W32k/K8k.
# v2 (18:20): arm (a) attempts were 1.4-1.5x longer even on outputs that never exceed the 24k visible budget, so the
# lengthening is likely the build (vLLM 0.30 / Triton / patches), not the window. Controls first: (d) 0.30+Triton full,
# (e) 0.30 default backend full (= the Kaggle build), then (b) W24k/K0, (c) W32k/K8k.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/models/memhole; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
serve() {  # $1 model dir, $2 head K (or "" for no patch use), $3 name
  sudo -n docker rm -f memhole >/dev/null 2>&1
  sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=${2:-0} \
    -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $1 --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
    --reasoning-parser qwen3 --quantization compressed-tensors ${ATTN_FLAG} --no-enable-prefix-caching \
    --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
  T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then
      sudo -n docker logs memhole > $A/runs/$3.server_fail.log 2>&1; return 1; fi; done
}
sampler() {  # KV usage + running requests every 60 s
  while sleep 60; do echo "$(date +%s) $(curl -s http://127.0.0.1:18081/metrics | grep -E '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting)' | awk '{printf "%s=%s ", $1, $2}')"; done
}
arm() {  # $1 model dir, $2 K, $3 NAME, $4 plateau-check (1/0)
  NAME=$3; OUT=$A/runs/$NAME; mkdir -p $OUT
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (memory-hole arm; container memhole)" >> $SCHED
  serve $1 $2 $NAME || { echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (server did not start)" >> $SCHED; return 1; }
  sudo -n docker logs memhole 2>&1 | grep -i "applied\|patched\|rswa\|KV cache size" > $OUT/serve_check.txt
  if [ "$4" = 1 ]; then  # single long request: KV should plateau once generated tokens exceed K + W
    ( sampler > $OUT/plateau_metrics.log ) & SP=$!
    python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT/plateau --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
      --effort xhigh --max-tokens 65536 --attempts 1 --concurrency 1 --template $D/arcprize_system_prompt.txt \
      --targets $M/plateau_target.json > $OUT/plateau.log 2>&1
    kill $SP
  fi
  ( sampler > $OUT/kv_metrics.log ) & SP=$!
  python3 $D/direct_arm.py --challenges $D/eval120_challenges.json --out $OUT --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
    --effort xhigh --max-tokens 245760 --attempts 1 --concurrency 16 --template $D/arcprize_system_prompt.txt \
    --deadline-seconds 30000 --save-traces > $OUT/direct.log 2>&1
  kill $SP; sudo -n docker logs memhole > $OUT/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
}
ATTN_FLAG="--attention-backend TRITON_ATTN"
# v3 order: (e) the Kaggle build first (lab: Triton barely lengthened on the 3090; suspect vLLM 0.29 -> 0.30)
# wait for arm (a) (started by the v1 queue) to finish, then finalize it
O=$A/runs/direct_xhigh_a1_eval120_memhole_w16k_k8k_gh200_20261008
while pgrep -f "direct_arm.py --challenges $D/eval120_challenges.json --out $O " >/dev/null; do sleep 60; done
pkill -f "memhole_queue_20261008.sh$" ; sleep 2
sudo -n docker logs memhole > $O/server.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH direct_xhigh_a1_eval120_memhole_w16k_k8k_gh200_20261008" >> $SCHED
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
ATTN_FLAG=""
arm $NV 0 direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008 0
ATTN_FLAG="--attention-backend TRITON_ATTN"
arm $NV 0 direct_xhigh_a1_eval120_vllm030_triton_full_gh200_20261008 0
arm $V/nvfp4-rswa24576 0 direct_xhigh_a1_eval120_memhole_w24k_k0_gh200_20261008 0
arm $V/nvfp4-rswa32768 8192 direct_xhigh_a1_eval120_memhole_w32k_k8k_gh200_20261008 0
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH memhole queue" >> $SCHED
