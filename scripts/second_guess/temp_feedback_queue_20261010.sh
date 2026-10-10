#!/bin/bash
# After the W32k/K0 arm: (1) temperature 0.6 chain eval120 attempt-1 arm (Tufa's Duck sampling; same 0.29 build and
# settings as chain3, so it compares with chain3's 64/172 at 9.29M tokens); (2) OPSD-style privileged-feedback replay
# of the chain3 conversations on the Kaggle build (the self-distillation gap: how many wrong answers the model fixes
# when told which cells are wrong). Both preemptible by an 'ARC-3: CLAIMS GPU' line. User 10-09: "do whatever has
# the most promise or gives the most information for the next submission".
set -u
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002; M=/home/ubuntu/arc2026-staged/memhole; SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm; NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
W32=direct_xhigh_a1_eval120_memhole_w32k_k0_gh200_20261009
claimed() { grep -q "^- [0-9-]* [0-9:]* ARC-3: CLAIMS GPU" $SCHED; }
until grep -q "FINISH $W32\|FAIL $W32" $SCHED || ! pgrep -f memhole_w32k_20261009.sh >/dev/null; do sleep 120; done
sleep 60
# ---- (1) temperature 0.6 ----
NAME=direct_xhigh_uncapped_a1_chain3_temp06_eval120_gh200_20261010
if ! claimed; then
  sed -e "s#direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008#$NAME#g" \
      -e "s/--attempts 1 --chain-tests --save-traces/--attempts 1 --chain-tests --temperature 0.6 --save-traces/" \
      $D/run_direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008.sh > $D/run_$NAME.sh
  grep -q -- "--temperature 0.6" $D/run_$NAME.sh && grep -q "$NAME" $D/run_$NAME.sh || { echo "sed failed"; exit 1; }
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (~4-5 h, preemptible by ARC-3 CLAIMS GPU; container direct-gh200)" >> $SCHED
  ( while sleep 300; do
      if claimed; then pkill -f "direct_arm.py.*$NAME"; sudo -n docker rm -f direct-gh200 >/dev/null 2>&1
        echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: STOPPED $NAME for ARC-3 claim" >> $SCHED; break; fi
      pgrep -f "run_$NAME.sh" >/dev/null || break
    done ) &
  flock -w 900 /home/ubuntu/gh200_gpu.lock bash $D/run_$NAME.sh > $D/$NAME.log 2>&1
  grep -q "STOPPED $NAME" $SCHED || echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH $NAME" >> $SCHED
fi
# ---- (2) privileged-feedback replay (Kaggle build: 0.30 default backend, full attention) ----
if ! claimed; then
  FB=$A/runs/feedback_replay_chain3_eval120_vllm030_gh200_20261010; mkdir -p $FB
  exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START feedback replay (OPSD gap screen, ~1.5 h; container memhole)" >> $SCHED
  sudo -n docker rm -f memhole >/dev/null 2>&1
  sudo -n docker run -d --name memhole --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 -e ARC_RSWA_HEAD=0 \
    -e ARC_RSWA_PREFIX_CAP=16384 -v $M:/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
    --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
    python3 /arc/scripts/lab/patch_rswa_head.py --site /usr/local/lib/python3.12/dist-packages && exec vllm serve $NV --served-model-name qwen38-nvfp4 \
    --host 127.0.0.1 --port 18081 --max-model-len 262144 --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 32768 --max-num-seqs 16 \
    --reasoning-parser qwen3 --quantization compressed-tensors --no-enable-prefix-caching \
    --mamba-ssm-cache-dtype float32 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2}'" > /dev/null
  T0=$(date +%s); ok=1; until curl -sf http://127.0.0.1:18081/health >/dev/null; do sleep 10
    if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=memhole | grep -q .; then ok=0; break; fi; done
  if [ $ok = 1 ]; then
    DIRECT_ARM_DIR=$D python3 $D/replay_second_guess.py $A/runs/direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/traces $FB \
      --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 --max-tokens 16384 --concurrency 16 --prompt feedback \
      --solutions $D/arc-agi-2_evaluation_solutions.json > $FB/run.log 2>&1
  else echo "serve failed" >> $FB/run.log; fi
  sudo -n docker rm -f memhole >/dev/null 2>&1
  echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FINISH feedback replay" >> $SCHED
fi
