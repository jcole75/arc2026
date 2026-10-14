#!/bin/bash
# C18: standing queue only; low, one independent attempt, EOS repair, fixed dev40.
# Exact q10 serving flags; 1-hour total cap including startup/cleanup. Preemptible.
set -euo pipefail
export TZ=America/Chicago
M=/home/ubuntu/arc2026-staged/memhole
D=$M/scripts/c18_20261013
MODE=${1:?mode required}
case "$MODE" in
  identity) NAME=low_repair_dev40_identity_c18_gh200_20261013; AUGMENT=none; SEED=20261013 ;;
  rot90) NAME=low_repair_dev40_rot90_c18_gh200_20261013; AUGMENT=rot90; SEED=20261014 ;;
  identity_seed2) NAME=low_repair_dev40_identity_seed2_c18_gh200_20261013; AUGMENT=none; SEED=20261014 ;;
  *) echo "Unknown C18 mode" >&2; exit 2 ;;
esac
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
NV=$A/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
OUT=$A/runs/$NAME
CONTAINER=memhole
TOTAL_SECONDS=3600
CLEANUP_RESERVE=240
CP=""; GUARD=""; CREATED=0; STARTED=0
OWNER_PID=$$
OWNER_LABEL=""
CLAIM_COUNT=0

# Actual claims; historical ARC-2 notes quote the protocol. Any new matching line also stops us.
claimed() { grep -qE '^(- [0-9T:+.-]+( [0-9:]+)?( (CT|CDT|CST))? )?ARC-3: CLAIMS GPU' "$SCHED"; }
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
  if [ "$CREATED" -eq 1 ] && [ "$(timeout 15s sudo -n docker inspect -f '{{index .Config.Labels "arc2026.c18-owner"}}' "$CONTAINER" 2>/dev/null)" = "$OWNER_LABEL" ]; then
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
    if [ ! -r "$SCHED" ] || claimed || new_claimed; then
      echo "$(stamp) stop: ARC-3 claim" >> "$OUT/job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    if [ "$(( $(date +%s) - T0 ))" -ge "$(( TOTAL_SECONDS - CLEANUP_RESERVE ))" ]; then
      echo "$(stamp) stop: 1-hour total wall cap (cleanup reserved)" >> "$OUT/job_events.log"
      kill -TERM "$OWNER_PID"
      return
    fi
    sleep 30
  done
}

# Pinned, CPU-only preflight. No labels/credentials or shared parser changes.
[ -r "$SCHED" ]
CLAIM_COUNT=$(grep -c 'ARC-3: CLAIMS GPU' "$SCHED" || true)
printf '%s  %s\n' \
  82ed1fcc8bcb69f3a88f9efb5a779b4c4093810e7de8562dd79fe4cc611456e2 "$D/direct_arm.py" \
  470efcd3a597828b5e8090c89a16aa3a84efc9c864a408b91fa2923a80575af7 "$D/answer_repair.py" \
  e7c62a4bd211867c6b538f66b8013b81f299663c82ca062f49a52bf439d6e4e8 "$D/eval120_challenges.json" \
  bfe76ee97fc3985f0883584eb1c7feb2949c910e103ced92134f3fba7737ad9b "$D/dev40_targets_20261013.json" \
  065e42f724bcfe3a735ded38d92b34a6a942604e653a0584cc08b1de9bdf70cc "$D/arcprize_system_prompt.txt" \
  9068c6a4866e21beb6abff512e87a8d4a50b98ae67cdb8e31c2ca658fed2f61d "$M/scripts/speed3090/patch_vllm030.py" | sha256sum -c -
python3 - "$D" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
ch = json.loads((p / "eval120_challenges.json").read_text())
targets = json.loads((p / "dev40_targets_20261013.json").read_text())
assert len(targets) == 40 and len({tuple(k) for k in targets}) == 40
assert all(t in ch and 0 <= j < len(ch[t]["test"]) for t, j in targets)
print("CPU preflight: 40 unique selected outputs; challenges only")
PY
if [ -e "$OUT" ]; then echo "C18 output already exists; refusing duplicate generation" >&2; exit 2; fi
if claimed || new_claimed; then exit 75; fi
exec 9>/home/ubuntu/gh200_gpu.lock
until flock -w 30 9; do if claimed || new_claimed; then exit 75; fi; done
if claimed || new_claimed; then exit 75; fi
GPU_PIDS=$(timeout 15s nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if printf '%s\n' "$GPU_PIDS" | grep -q '[0-9]'; then echo "GPU occupied; leaving workloads alone" >&2; exit 75; fi
if timeout 15s sudo -n docker inspect "$CONTAINER" >/dev/null 2>&1; then echo "memhole exists; refusing to touch it" >&2; exit 75; fi
mkdir -p "$OUT"
T0=$(date +%s)
OWNER_LABEL="$OWNER_PID-$T0"
echo "- $(stamp) ARC-2: START $NAME (1 h total; low; dev40; augment=$AUGMENT; seed=$SEED; preemptible; container memhole)" >> "$SCHED"
STARTED=1
echo "$(stamp) START" >> "$OUT/job_events.log"
cp "$0" "$OUT/QUEUED_JOB.sh"
sha256sum "$D/direct_arm.py" "$D/answer_repair.py" "$D/arcprize_system_prompt.txt" \
  "$D/eval120_challenges.json" "$D/dev40_targets_20261013.json" "$0" \
  "$M/scripts/speed3090/patch_vllm030.py" "$NV/generation_config.json" "$NV/chat_template.jinja" > "$OUT/source_hashes.txt"
watch_guard & GUARD=$!
CREATED=1
# shellcheck disable=SC2024
timeout 60s sudo -n docker run -d --name "$CONTAINER" --label "arc2026.c18-owner=$OWNER_LABEL" \
  --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
  -v "$M":/arc -v /lambda/nfs/east-3:/lambda/nfs/east-3 -v /var/cache/arc-qwen38-vllm030:/root/.cache/vllm \
  --entrypoint bash vllm/vllm-openai:v0.30.0 -c "python3 /arc/scripts/speed3090/patch_vllm030.py --site /usr/local/lib/python3.12/dist-packages && \
  exec vllm serve $NV --served-model-name qwen38-nvfp4 --host 127.0.0.1 --port 18081 --max-model-len 262144 \
  --kv-cache-memory-bytes 42949672960 --max-num-batched-tokens 8192 --max-num-seqs 24 --reasoning-parser qwen3 \
  --quantization compressed-tensors --enable-prefix-caching --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"attention_backend\":\"TRITON_ATTN\"}'" > "$OUT/container_id.txt"
until curl --max-time 5 -sf http://127.0.0.1:18081/health >/dev/null; do
  if [ "$(( $(date +%s) - T0 ))" -gt 900 ] || ! timeout 15s sudo -n docker inspect -f '{{.State.Running}}' "$CONTAINER" | grep -q true; then
    echo "$(stamp) server startup failed or exceeded 15 minutes" >> "$OUT/job_events.log"
    exit 1
  fi
  sleep 10
done
curl --max-time 5 -sf http://127.0.0.1:18081/v1/models > "$OUT/models.json"
python3 -c 'import json,sys; assert "qwen38-nvfp4" in [r["id"] for r in json.load(open(sys.argv[1]))["data"]]' "$OUT/models.json"
# shellcheck disable=SC2024
timeout 15s sudo -n docker inspect "$CONTAINER" > "$OUT/container_inspect.json"
REMAINING=$(( TOTAL_SECONDS - ($(date +%s) - T0) - CLEANUP_RESERVE ))
if [ "$REMAINING" -le 30 ]; then echo "No client time remaining" >&2; exit 1; fi
# Generation-config temperature/top-k/top-p unchanged from q10. No thinking budget.
setsid timeout --signal=TERM --kill-after=15s "${REMAINING}s" \
  sudo -n docker exec --user "$(id -u):$(id -g)" "$CONTAINER" \
  python3 /arc/scripts/c18_20261013/direct_arm.py --challenges /arc/scripts/c18_20261013/eval120_challenges.json \
  --targets /arc/scripts/c18_20261013/dev40_targets_20261013.json --out "$OUT" \
  --base-url http://127.0.0.1:18081 --model qwen38-nvfp4 --effort low --max-tokens 102400 \
  --repair-on-eos --repair-tokenizer "$NV" --attempts 1 --concurrency 16 \
  --augment "$AUGMENT" --seed-base "$SEED" --save-traces \
  --template /arc/scripts/c18_20261013/arcprize_system_prompt.txt \
  --deadline-seconds "$(( REMAINING - 15 ))" --hard-deadline-seconds "$REMAINING" > "$OUT/direct.log" 2>&1 & CP=$!
wait "$CP"
CP=""
python3 - "$OUT" <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
p = Path(sys.argv[1])
rows = [json.loads(line) for line in (p / "records.jsonl").read_text().splitlines() if line.strip()]
targets = {tuple(k) for k in json.loads((p / "run_manifest.json").read_text())["targets"]}
assert len(rows) == 40 and {(r["task"], r["test_index"]) for r in rows} == targets
(p / "DONE.json").write_text(json.dumps({"created_ct": datetime.now(ZoneInfo("America/Chicago")).isoformat(),
                                       "outputs": len(rows), "all_records_returned": True}) + "\n")
PY
