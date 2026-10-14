#!/bin/bash
# C17: queue only, q22 < q22z < q23. Existing low run; one <=4096-token continuation per EOS/no-grid trace.
# Exact q10 vLLM 0.30 NVFP4 serving flags. Expected ~20 min; hard total cap 30 min, preemptible.
set -euo pipefail
export TZ=America/Chicago
M=/home/ubuntu/arc2026-staged/memhole
D=$M/scripts/c17_20261013
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
NAME=low_answer_repair_eval120_c17_gh200_20261013
OUT=$A/runs/direct_low_a1_eval120_vllm030_default_gh200_20261011
CONTAINER=memhole
TOTAL_SECONDS=1800
CP=""; GUARD=""; CREATED=0; STARTED=0
OWNER_PID=$$
OWNER_LABEL=""
CLAIM_COUNT=0

# Actual claim entries or a standalone claim; historical ARC-2 entries quote the protocol too.
claimed() { last=$(grep -E "ARC-3: CLAIMS GPU|ARC-3: .*(GPU free for ARC-2|GPU free \(|RELEASE|NO CLAIM)" $SCHED | tail -1); echo "$last" | grep -q "ARC-3: CLAIMS GPU"; }
new_claimed() { [ "$(grep -c 'ARC-3: CLAIMS GPU' "$SCHED" || true)" -gt "$CLAIM_COUNT" ]; }
stamp() { date '+%F %H:%M:%S %Z'; }

cleanup() {
  local status=$?
  trap - EXIT TERM INT
  set +e
  if [ -n "$GUARD" ]; then kill "$GUARD" 2>/dev/null; wait "$GUARD" 2>/dev/null; fi
  if [ -n "$CP" ]; then
    kill -TERM -- "-$CP" 2>/dev/null
    sleep 1
    kill -KILL -- "-$CP" 2>/dev/null
    wait "$CP" 2>/dev/null
  fi
  if [ "$CREATED" -eq 1 ] && [ "$(timeout 15s sudo -n docker inspect -f '{{index .Config.Labels "arc2026.c17-owner"}}' "$CONTAINER" 2>/dev/null)" = "$OWNER_LABEL" ]; then
    curl --max-time 5 -s http://127.0.0.1:18081/metrics > "$OUT/repair_metrics_end.txt"
    timeout 45s sudo -n docker logs "$CONTAINER" > "$OUT/repair_server.log" 2>&1
    timeout 45s sudo -n docker rm -f "$CONTAINER" >/dev/null 2>&1
  fi
  if [ "$STARTED" -eq 1 ]; then
    echo "- $(stamp) ARC-2: FINISH $NAME (rc=$status; see $OUT/repair_job_events.log)" >> "$SCHED"
    echo "$(stamp) FINISH rc=$status" >> "$OUT/repair_job_events.log"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

watch_guard() {
  while true; do
    if [ ! -r "$SCHED" ] || claimed || new_claimed; then
      echo "$(stamp) stop: ARC-3 claim" >> "$OUT/repair_job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    if [ "$(( $(date +%s) - T0 ))" -ge "$TOTAL_SECONDS" ]; then
      echo "$(stamp) stop: 30-minute total wall cap" >> "$OUT/repair_job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    sleep 30
  done
}

# Validate all 111 source traces without any GPU use. No labels or credentials are staged.
[ -r "$SCHED" ]
CLAIM_COUNT=$(grep -c 'ARC-3: CLAIMS GPU' "$SCHED" || true)
[ -f "$D/answer_repair.py" ] && [ -f "$D/direct_arm.py" ]
[ -f "$M/scripts/speed3090/patch_vllm030.py" ]
printf '%s  %s\n' \
  470efcd3a597828b5e8090c89a16aa3a84efc9c864a408b91fa2923a80575af7 "$D/answer_repair.py" \
  75e8244db561eee3a4dd06cbac22193978b7278f8d9d20cff50b414cdbcc8476 "$D/direct_arm.py" | sha256sum -c -
python3 "$D/answer_repair.py" --run-dir "$OUT" --model qwen38-nvfp4 --effort low \
  --temperature 1.0 --tokenizer "$NV" --expected-records 172 --expected-eligible 111 \
  --preflight > "$OUT/repair_preflight.json"
if [ -f "$OUT/repair_summary.json" ] && python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$OUT/repair_summary.json"; then
  echo "All eligible requests already returned; no GPU job needed"
  exit 0
fi
if claimed || new_claimed; then exit 75; fi
exec 9>/home/ubuntu/gh200_gpu.lock
until flock -w 30 9; do if claimed || new_claimed; then exit 75; fi; done
if claimed || new_claimed; then exit 75; fi
GPU_PIDS=$(timeout 15s nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if printf '%s\n' "$GPU_PIDS" | grep -q '[0-9]'; then echo "GPU occupied; leaving workloads alone" >&2; exit 75; fi
if timeout 15s sudo -n docker inspect "$CONTAINER" >/dev/null 2>&1; then echo "memhole exists; refusing to touch it" >&2; exit 75; fi
T0=$(date +%s)
OWNER_LABEL="$OWNER_PID-$T0"
echo "- $(stamp) ARC-2: START $NAME (~20 min; 30 min hard total cap; preemptible; container memhole)" >> "$SCHED"
STARTED=1
echo "$(stamp) START" >> "$OUT/repair_job_events.log"
cp "$0" "$OUT/REPAIR_QUEUED_JOB.sh"
sha256sum "$D/answer_repair.py" "$D/direct_arm.py" "$M/scripts/speed3090/patch_vllm030.py" \
  "$NV/generation_config.json" "$NV/chat_template.jinja" > "$OUT/repair_source_hashes.txt"
watch_guard & GUARD=$!
CREATED=1
# shellcheck disable=SC2024
timeout 60s sudo -n docker run -d --name "$CONTAINER" --label "arc2026.c17-owner=$OWNER_LABEL" \
  --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
  -v "$M":/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18081 --max-model-len 262144 \
  --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 8192 --max-num-seqs 24 --reasoning-parser qwen3 \
  --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"attention_backend\":\"TRITON_ATTN\"}'" > "$OUT/repair_container_id.txt"
until curl --max-time 5 -sf http://127.0.0.1:18081/health >/dev/null; do
  if [ "$(( $(date +%s) - T0 ))" -gt 900 ] || ! timeout 15s sudo -n docker inspect -f '{{.State.Running}}' "$CONTAINER" | grep -q true; then
    echo "$(stamp) server startup failed or exceeded 15 minutes" >> "$OUT/repair_job_events.log"
    exit 1
  fi
  sleep 10
done
curl --max-time 5 -sf http://127.0.0.1:18081/v1/models > "$OUT/repair_models.json"
python3 -c 'import json,sys; assert "qwen38-nvfp4" in [r["id"] for r in json.load(open(sys.argv[1]))["data"]]' "$OUT/repair_models.json"
# shellcheck disable=SC2024
timeout 15s sudo -n docker inspect "$CONTAINER" > "$OUT/repair_container_inspect.json"
REMAINING=$(( TOTAL_SECONDS - ($(date +%s) - T0) - 120 ))
if [ "$REMAINING" -gt 1200 ]; then REMAINING=1200; fi
if [ "$REMAINING" -le 0 ]; then echo "No repair time remaining" >&2; exit 1; fi
# User-owned artifacts; transformers is installed in the serve image for the CPU-only fallback renderer.
setsid timeout --signal=TERM --kill-after=15s "${REMAINING}s" \
  sudo -n docker exec --user "$(id -u):$(id -g)" "$CONTAINER" \
  python3 /arc/scripts/c17_20261013/answer_repair.py --run-dir "$OUT" --base-url http://127.0.0.1:18081 \
  --model qwen38-nvfp4 --effort low --temperature 1.0 --max-tokens 4096 --concurrency 24 \
  --tokenizer "$NV" --endpoint auto --expected-records 172 --expected-eligible 111 --resume \
  --deadline-seconds "$(( REMAINING - 15 ))" --request-timeout 300 > "$OUT/repair.log" 2>&1 & CP=$!
wait "$CP"
CP=""
