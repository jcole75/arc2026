#!/bin/bash
# C16 shared queue job: direct_then_program or heldout_pair on frozen dev40.
# Same vLLM 0.30 / NVFP4 / fp8 KV / fp32 SSM / MTP-2 / prefix-cache flags as q10.
# 2.5-hour total wall cap including startup/cleanup; preemptible. Queue only.
set -euo pipefail
export TZ=America/Chicago
P=/home/ubuntu/arc2026-staged/direct_gh200_20261002
D=$P/program_arm_c16_20261013
MODE=${1:?mode required}
case "$MODE" in
  direct_then_program) NAME=program_v2_direct_then_program_dev40_c16_gh200_20261013; REPAIRS=1; FEEDBACK_TOKENS=24576 ;;
  heldout_pair) NAME=program_v1_heldout_dev40_c16_gh200_20261013; REPAIRS=2; FEEDBACK_TOKENS=32768 ;;
  *) echo "Unknown C16 mode" >&2; exit 2 ;;
esac
M=/home/ubuntu/arc2026-staged/memhole
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
OUT=$A/runs/$NAME
CONTAINER=memhole-c16-$MODE
TOTAL_SECONDS=9000
CLEANUP_RESERVE=180
CP=""; GUARD=""; CREATED=0; STARTED=0
OWNER_PID=$$
OWNER_LABEL=""

# Match actual claim entries (and a standalone claim), not historical ARC-2 notes quoting the protocol.
claimed() { grep -qE '^(- [0-9-]+ [0-9:]+( (CT|CDT|CST))? )?ARC-3: CLAIMS GPU' "$SCHED"; }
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
  if [ "$CREATED" -eq 1 ] && [ "$(timeout 15s sudo -n docker inspect -f '{{index .Config.Labels "arc2026.c16-owner"}}' "$CONTAINER" 2>/dev/null)" = "$OWNER_LABEL" ]; then
    curl --max-time 5 -s http://127.0.0.1:18081/metrics > "$OUT/metrics_end.txt"
    timeout 45s sudo -n docker logs "$CONTAINER" > "$OUT/server.log" 2>&1
    timeout 45s sudo -n docker rm -f "$CONTAINER" >/dev/null 2>&1
  fi
  if [ "$STARTED" -eq 1 ]; then
    echo "- $(stamp) ARC-2: FINISH $NAME (rc=$status; see $OUT/job_events.log)" >> "$SCHED"
    echo "$(stamp) FINISH rc=$status" >> "$OUT/job_events.log"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

watch_guard() {
  while true; do
    if [ ! -r "$SCHED" ] || claimed; then
      echo "$(stamp) stop: ARC-3 claim" >> "$OUT/job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    if [ "$(( $(date +%s) - T0 ))" -ge "$(( TOTAL_SECONDS - CLEANUP_RESERVE ))" ]; then
      echo "$(stamp) stop: 2.5-hour total wall cap (cleanup reserved)" >> "$OUT/job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    sleep 30
  done
}

# CPU preflight precedes any GPU ownership or server startup. No credentials copied.
[ -r "$SCHED" ]
[ -f "$D/program_arm.py" ] && [ -f "$D/program_sandbox.py" ] && [ -f "$D/program_arm_direct.py" ]
[ -f "$D/program_arm_variants.py" ]
[ -f "$P/eval120_challenges.json" ] && [ -f "$P/arcprize_system_prompt.txt" ]
[ -f "$P/dev40_targets_20261013.json" ]
(cd "$D" && sha256sum -c STAGED_SHA256SUMS)
printf '%s  %s\n' bfe76ee97fc3985f0883584eb1c7feb2949c910e103ced92134f3fba7737ad9b "$P/dev40_targets_20261013.json" | sha256sum -c -
printf '%s  %s\n' e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 "$P/eval120_challenges.json" | sha256sum -c -
printf '%s  %s\n' 9068c6a4866e21beb6abff512e87a8d4a50b98ae67cdb8e31c2ca658fed2f61d "$M/scripts/speed3090/patch_vllm030.py" | sha256sum -c -
python3 "$D/program_arm.py" --sandbox-self-test
if [ -f "$OUT/records.jsonl" ]; then echo "Refusing to overwrite existing C16 records" >&2; exit 1; fi
claimed && exit 75
exec 9>/home/ubuntu/gh200_gpu.lock
until flock -w 30 9; do claimed && exit 75; done
claimed && exit 75
GPU_PIDS=$(timeout 15s nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if printf '%s\n' "$GPU_PIDS" | grep -q '[0-9]'; then echo "GPU already occupied; leaving workloads alone" >&2; exit 75; fi
if timeout 15s sudo -n docker inspect "$CONTAINER" >/dev/null 2>&1; then echo "C16 container already exists; refusing to touch it" >&2; exit 75; fi
mkdir -p "$OUT"
T0=$(date +%s)
OWNER_LABEL="$OWNER_PID-$T0"
echo "- $(stamp) ARC-2: START $NAME (2.5 h total, preemptible; container $CONTAINER)" >> "$SCHED"
STARTED=1
echo "$(stamp) START" >> "$OUT/job_events.log"
cp "$0" "$OUT/QUEUED_JOB.sh"
sha256sum "$D/program_arm.py" "$D/program_sandbox.py" "$D/program_arm_direct.py" \
  "$D/program_arm_variants.py" "$P/arcprize_system_prompt.txt" "$P/eval120_challenges.json" \
  "$P/dev40_targets_20261013.json" "$0" "$M/scripts/speed3090/patch_vllm030.py" > "$OUT/source_hashes.txt"
watch_guard & GUARD=$!

CREATED=1
# Output redirections intentionally run as ubuntu, keeping artifacts user-owned.
# shellcheck disable=SC2024
timeout 60s sudo -n docker run -d --name "$CONTAINER" --label "arc2026.c16-owner=$OWNER_LABEL" \
  --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
  -v "$M":/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18081 --max-model-len 262144 \
  --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 8192 --max-num-seqs 24 --reasoning-parser qwen3 \
  --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --mamba-ssm-cache-dtype float32 \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"attention_backend\":\"TRITON_ATTN\"}'" > "$OUT/container_id.txt"
until curl --max-time 5 -sf http://127.0.0.1:18081/health >/dev/null; do
  if [ "$(( $(date +%s) - T0 ))" -gt 2400 ] || ! timeout 15s sudo -n docker inspect -f '{{.State.Running}}' "$CONTAINER" | grep -q true; then
    echo "$(stamp) server startup failed" >> "$OUT/job_events.log"
    exit 1
  fi
  sleep 10
done
# shellcheck disable=SC2024
timeout 15s sudo -n docker inspect "$CONTAINER" > "$OUT/container_inspect.json"
REMAINING=$(( TOTAL_SECONDS - ($(date +%s) - T0) - CLEANUP_RESERVE ))
if [ "$REMAINING" -le 1800 ]; then echo "Insufficient client time after startup" >&2; exit 1; fi
setsid timeout --signal=TERM --kill-after=30s "${REMAINING}s" \
  python3 "$D/program_arm.py" --mode "$MODE" --challenges "$P/eval120_challenges.json" \
  --targets "$P/dev40_targets_20261013.json" --out "$OUT" \
  --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 --effort xhigh --max-tokens 102400 \
  --attempts 1 --concurrency 16 --chain-tests --seed-base 20261013 \
  --feedback-rounds "$REPAIRS" --feedback-max-tokens "$FEEDBACK_TOKENS" --context-tokens 262144 \
  --chain-max-tokens 102400 --deadline-seconds "$(( REMAINING - 300 ))" \
  --hard-deadline-seconds "$(( REMAINING - 30 ))" --stream-tokens-per-second 50 \
  --template "$P/arcprize_system_prompt.txt" --save-traces > "$OUT/program.log" 2>&1 & CP=$!
wait "$CP"
CP=""
