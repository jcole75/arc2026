#!/bin/bash
# ARC-2 harness-variant queue on the GH200 (10-25, goal: eval > 60 %): Flash-Next NVFP4 (stock container as q62),
# 6 lanes (16 left 1.7 GiB KV, 10-25), 98k context; runs each variant in variants_gh.json on panel_v60 (60 eval outputs, seed 20261031, 64k cap,
# xhigh, chain tests) back to back; stops at an ARC-3 claim or the wall cap. Start: bash q70_hv_gh200.sh
set -u
SCHED=/home/ubuntu/GH200_SCHEDULE.md; A=/lambda/nfs/east-3/arc2026-drm; B=/home/ubuntu/arc3-agent-research-20260925
R=/home/ubuntu/arc2026-staged/hv_20261025
NAME=flashnext_nvfp4_harness_variants_gh200_20261025; OUT=$A/runs/$NAME; mkdir -p $OUT; PORT=18083; C=arc2-hv-flash
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
exec 9>/home/ubuntu/gh200_gpu.lock; flock 9
claimed && { echo "ARC-3 holds a claim; not starting"; exit 75; }
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: START $NAME (harness variants on panel_v60, 6 lanes, preemptible; container $C port $PORT)" >> $SCHED
sudo -n docker rm -f $C >/dev/null 2>&1
# 10-25 16:45: started 2 min after ARC-3's release while its container still held GPU memory -> 2.9 GiB KV, serve
# failed; wait (up to 10 min) until the GPU is really free
for i in $(seq 40); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -lt 4000 ] && break; sleep 15; done
sudo -n docker run -d --name $C --gpus all --ipc=host --network host --cap-add SYS_PTRACE \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 \
  -v $B/models/flash-next-nvfp4-e1b0da67618c:/models/base:ro \
  -v $B/protocol/connector_mrv2.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/ple_offload/connector.py:ro \
  -v $B/flash-vllm-cache:/root/.cache/vllm \
  vllm/vllm-openai@sha256:3b0e188ffceb3d07e09c3cb5215433a0020eacf02d7f882ed3a8bfd15454477e \
  --model /models/base --tokenizer /models/base --host 127.0.0.1 --port $PORT --dtype bfloat16 \
  --served-model-name fnx --distributed-executor-backend mp \
  --max-model-len 98304 --max-num-seqs 6 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
  --enable-chunked-prefill --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":{"count":999,"width":256,"height":256},"video":0}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}' --cpu-offload-gb 16 > $OUT/docker_run.out 2>&1
T0=$(date +%s); until curl -sf http://127.0.0.1:$PORT/health >/dev/null; do sleep 15
  if [ $(( $(date +%s) - T0 )) -gt 2400 ] || ! sudo -n docker ps -q -f name=$C | grep -q .; then
    sudo -n docker logs $C > $OUT/server_fail.log 2>&1; sudo -n docker rm -f $C; echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: FAIL $NAME (serve)" >> $SCHED; exit 1; fi; done
HARD=$(( $(date +%s) + ${HV_HOURS:-6} * 3600 ))
python3 - "$R/variants_gh.json" > $OUT/variants.tsv <<'PY'
import json, sys
for v in json.load(open(sys.argv[1])):
    print(v["name"] + "\t" + json.dumps(v["args"]))
PY
while IFS=$'\t' read -r VNAME VARGS; do
  [ -f $OUT/v_$VNAME/DONE ] && continue
  mapfile -t EXTRA < <(python3 -c "import json,sys;[print(a) for a in json.loads(sys.argv[1])]" "$VARGS")
  # direct_arm refuses --resume with views / colour perms / two answers (hv-r1b lost 2 of 3 variants to it, 10-25)
  case "$VARGS" in *--augment*|*--color-perm*|*--two-answers*|*--joint-tests*|*--rule-transfer*|*--hint-file*|*--repair-on-eos*) RESUME=();;
    *) RESUME=(--resume);; esac
  ( python3 $R/direct_arm.py --challenges $R/arc-agi-2_evaluation_challenges.json --targets $R/panel_v60.json \
      --out $OUT/v_$VNAME --base-url http://127.0.0.1:$PORT --model fnx --effort xhigh --max-tokens 65536 \
      --attempts 1 --concurrency 6 --chain-tests --context-tokens 98304 --seed-base 20261031 \
      --template $R/arcprize_system_prompt.txt "${RESUME[@]}" --save-traces "${EXTRA[@]}" ) > $OUT/v_$VNAME.log 2>&1 & CP=$!
  while kill -0 $CP 2>/dev/null; do
    claimed && { kill $CP; echo "stopped for ARC-3 claim" >> $OUT/v_$VNAME.log; break 2; }
    [ $(date +%s) -ge $HARD ] && { kill $CP; echo "stopped at the wall cap" >> $OUT/v_$VNAME.log; break 2; }
    sleep 30; done
  wait $CP 2>/dev/null && touch $OUT/v_$VNAME/DONE
done < $OUT/variants.tsv
sudo -n docker logs $C > $OUT/server.log 2>&1; sudo -n docker rm -f $C >/dev/null 2>&1
echo "- $(TZ=America/Chicago date '+%F %H:%M') ARC-2: RELEASE $NAME done (GPU free)" >> $SCHED
