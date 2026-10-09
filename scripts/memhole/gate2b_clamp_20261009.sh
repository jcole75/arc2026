#!/bin/bash
# Gate 2b (lab correction): gate 2's re-score protected the whole 54k-token "prompt" (= prompt + generated ids), i.e.
# it was full attention. With patch_rswa_prefix_max.py and ARC_RSWA_PREFIX_MAX=13992 (this trace's prompt), the
# re-score masks exactly as the decode did. SDc = W16k/K8k, MTP-2, clamp on; compare with SA (full attention noise).
set -u
M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/models/memhole
G=$A/runs/rswa_exactness_gh200_20261009; TR=$A/runs/direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008/traces/0934a4d8_0_a1.json.gz
until grep -q "FINISH direct_xhigh_uncapped_a1_chain3_twoanswers_eval120_gh200_20261009\|STOPPED direct_xhigh_uncapped_a1_chain3_twoanswers" $SCHED; do sleep 120; done
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START rswa gate 2b (prefix clamp re-score, 1 server, ~30 min)" >> $SCHED
sudo -n docker rm -f memhole >/dev/null 2>&1
sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=8192 \
  -e ARC_RSWA_PREFIX_CAP=16384 -e ARC_RSWA_PREFIX_MAX=13992 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && \
  python3 /arc/scripts/lab/patch_rswa_prefix_max.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $V/nvfp4-rswa16384 --served-model-name qwen38-nvfp4 \
  --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
  --reasoning-parser qwen3 --quantization compressed-tensors --attention-backend TRITON_ATTN --no-enable-prefix-caching \
  --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
T0=$(date +%s); ok=1; until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then ok=0; break; fi; done
if [ $ok = 1 ]; then
  timeout 3600 python3 $M/rswa_exactness.py --trace $TR --out $G --tag SDc --selfcheck-tokens 40000 >> $G/gate2b.log 2>&1
  python3 $M/rswa_exactness.py --out $G --selfcheck-compare SA SD SDc > $G/compare_self_clamp.txt 2>&1
else echo "serve failed" >> $G/gate2b.log; fi
sudo -n docker logs memhole > $G/server_SDc.log 2>&1; sudo -n docker rm -f memhole >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH rswa gate 2b ($G/compare_self_clamp.txt)" >> $SCHED
echo GATE2B_DONE >> $G/gate2b.log
