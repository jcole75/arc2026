#!/bin/bash
# GH200 (ARC-2 job, under the shared lock): NVFP4 reference traces with full text for the 3090 quant-fidelity NLL
# check. 8 holdout30 tasks, xhigh, T=1, <=40k tokens each.
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; SCHED=/home/ubuntu/GH200_SCHEDULE.md
OUT=/lambda/nfs/east-3/arc2026-drm/runs/nvfp4_traces_20261005; mkdir -p $OUT
M=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
IMG=vllm/vllm-openai:v0.29.0
grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED && { echo "ARC-3 claimed; skip"; exit 0; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START nvfp4_traces_20261005 (~30 min; container nvfp4-traces; preemptible)" >> $SCHED
run() {
  sudo docker rm -f nvfp4-traces >/dev/null 2>&1
  sudo docker run -d --name nvfp4-traces --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -v $M:/models/current:ro \
    -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm $IMG --model /models/current --served-model-name q27 \
    --host 127.0.0.1 --port 18082 --max-model-len 131072 --max-num-seqs 16 --reasoning-parser qwen3 --generation-config vllm \
    --quantization compressed-tensors --speculative-config '{"method":"mtp","num_speculative_tokens":2}' > $OUT/docker_start.log 2>&1
  T0=$(date +%s)
  until curl -sf http://127.0.0.1:18082/health >/dev/null; do sleep 10; [ $(( $(date +%s) - T0 )) -gt 1500 ] && return 1; done
  sudo docker run --rm --network host -v $D:$D -v $M:$M:ro -v $OUT:$OUT --entrypoint python3 $IMG \
    $D/tr/gen_traces.py --base-url http://127.0.0.1:18082 --model q27 --tokenizer $M --n 8 --skip 0 --concurrency 8 \
    --max-tokens 40000 --out $OUT/traces.jsonl > $OUT/gen.log 2>&1
}
export -f run; export D M OUT IMG
flock -w 900 /home/ubuntu/gh200_gpu.lock bash -c run
sudo docker logs nvfp4-traces > $OUT/server.log 2>&1; sudo docker rm -f nvfp4-traces >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH nvfp4_traces_20261005" >> $SCHED
echo TRACES_DONE >> $OUT/gen.log
