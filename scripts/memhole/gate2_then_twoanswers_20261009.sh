#!/bin/bash
# Gate 2 (2026-10-09 ~06:40 CT): gate 1 showed the R-SWA path is bit-exact with nothing hidden (B = A, D = A12), and arm
# (a)'s lengthening grows with length (A/E 1.16 at 24-48k, 1.45-1.47 above 48k), i.e. it sits where eviction happens.
# Decode/prefill self-consistency past the eviction point: greedy 40k tokens then teacher-forced prompt_logprobs of the
# same ids, per position bucket. Servers: A full attention MTP-2 (baseline mismatch level), D W16k/K8k MTP-2, Dn W16k/K8k
# without MTP (q=1 single stream takes the 3D kernel; MTP verify q=3 takes 2D, so SD vs SDn also changes the kernel).
# SA and SD also run a loaded pass (15 filler streams + probe = max-num-seqs 16) for block reuse / mixed batches. Then the two-answers eval120 arm (replaces twoanswers_queue_20261009.sh's wait).
set -u
D0=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; V=$A/models/memhole; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
G=$A/runs/rswa_exactness_gh200_20261009; TR=$A/runs/direct_xhigh_a1_eval120_vllm030_default_full_gh200_20261008/traces/0934a4d8_0_a1.json.gz
serve() {  # $1 model dir, $2 head K, $3 spec config ("" = none)
  sudo -n docker rm -f memhole >/dev/null 2>&1
  SPEC=""; [ -n "$3" ] && SPEC="--speculative-config '$3'"
  sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=${2:-0} \
    -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $1 --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
    --reasoning-parser qwen3 --quantization compressed-tensors --attention-backend TRITON_ATTN --no-enable-prefix-caching \
    --mamba-ssm-cache-dtype float32 $SPEC" > /dev/null
  T0=$(date +%s); until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then return 1; fi; done
}
while pgrep -f "memhole_queue3_20261009.sh" >/dev/null; do sleep 60; done
(
  flock 9
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START rswa gate 2 (decode/prefill self-consistency past eviction, 2 servers, single-stream + loaded passes, MTP-2 throughout, ~1.2 h)" >> $SCHED
  MTP='{"method":"mtp","num_speculative_tokens":2}'
  # every pass keeps MTP-2, as in arm (a), the baselines and the Kaggle build (user: same speculative settings as compared)
  for spec in "SA|$NV|0|$MTP" "SD|$V/nvfp4-rswa16384|8192|$MTP"; do
    IFS='|' read -r tag dir k sp <<< "$spec"
    if serve $dir $k "$sp"; then
      timeout 3600 python3 $M/rswa_exactness.py --trace $TR --out $G --tag $tag --selfcheck-tokens 40000 >> $G/gate2.log 2>&1
      # loaded pass (lab: block reuse/batch mixing only happen under concurrency): probe beside 15 filler streams (server max-num-seqs 16)
      timeout 5400 python3 $M/rswa_exactness.py --trace $TR --out $G --tag ${tag}L --selfcheck-tokens 40000 --fillers 15 >> $G/gate2.log 2>&1
      sudo -n docker logs memhole > $G/server_$tag.log 2>&1
    else echo "serve failed $tag" >> $G/gate2.log; sudo -n docker logs memhole > $G/server_$tag.log 2>&1; fi
    sudo -n docker rm -f memhole >/dev/null 2>&1
  done
  python3 $M/rswa_exactness.py --out $G --selfcheck-compare SA SAL SD SDL > $G/compare_self.txt 2>&1
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH rswa gate 2 ($G/compare_self.txt)" >> $SCHED
  echo GATE2_DONE >> $G/gate2.log
) 9>/home/ubuntu/gh200_gpu.lock
exec bash $D0/twoanswers_queue_20261009.sh
