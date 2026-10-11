#!/bin/bash
# H100 queue v2 (Codex critique 10-10): after the fp8-KV arm, run the verification follow-up replays here instead of on
# the GH200 (verify / verify_alt / alt at 32k, Kaggle build, 16 streams). W40k seed 2 dropped (closed lever).
set -u
S=/home/ubuntu/arc2026-staged; M=/home/ubuntu/models/unsloth-Qwen3.8-27B-NVFP4; SCHED=/home/ubuntu/H100_SCHEDULE.md; TR=$S/chain3_traces
until grep -q "FINISH direct_xhigh_a1_eval120_vllm030_triton_fp8kv_h100_20261010\|FAIL direct_xhigh_a1_eval120_vllm030_triton_fp8kv_h100_20261010" $SCHED 2>/dev/null; do sleep 60; done
exec 9>/home/ubuntu/h100_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: START verify-followup replays (verify / verify_alt / alt at 32k)" >> $SCHED
sudo docker rm -f arm >/dev/null 2>&1
sudo docker run -d --name arm --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 -e ARC_RSWA_PREFIX_CAP=16384 \
  -v $S:/arc -v /home/ubuntu/models:/home/ubuntu/models --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $M --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 38654705664 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching --mamba-ssm-cache-dtype float32 \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); ok=1; until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo docker ps -q -f name=arm | grep -q .; then ok=0; break; fi; done
if [ $ok = 1 ]; then
  for v in verify verify_alt alt; do
    O=/home/ubuntu/runs/followup_${v}_32k_chain3_eval120_vllm030_h100_20261011; mkdir -p $O
    DIRECT_ARM_DIR=$S python3 $S/replay_second_guess.py $TR $O --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 \
      --max-tokens 32768 --concurrency 16 --prompt $v --seed 3000 --context-tokens 262144 > $O/run.log 2>&1
    echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FINISH followup variant $v" >> $SCHED
  done
else echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FAIL verify-followup replays (serve)" >> $SCHED; fi
sudo docker rm -f arm >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2 H100: FINISH verify-followup replays" >> $SCHED
