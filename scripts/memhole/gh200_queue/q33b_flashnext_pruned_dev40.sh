#!/bin/bash
# C23: staged for the standing runner only. Never launch manually.
# q33 model/sampling, MTP3, direct xhigh/102400/a1/chain-tests; target-only prune12.
# The latest reservation event wins. All new mounts/cache/output are ARC-2-owned.
set -Eeuo pipefail
umask 022
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002
S=/home/ubuntu/arc2026-staged/memhole/c23_20261015
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
NAME=direct_xhigh_a1_flashnext_prune12_dev40_gh200_20261015
OUT=$A/runs/$NAME
C=memhole-c23-prune12-dev40
PORT=18083
IMAGE=vllm/vllm-openai@sha256:3b0e188ffceb3d07e09c3cb5215433a0020eacf02d7f882ed3a8bfd15454477e
SP=/usr/local/lib/python3.12/dist-packages
CP= WP= OWNER= STARTED=0

claimed() { python3 "$S/c23_gh200_guard.py" claimed "$SCHED"; }
append() { printf -- '- %s ARC-2: %s %s\n' "$(TZ=America/Chicago date '+%F %H:%M:%S %Z')" "$1" "$2" >> "$SCHED"; }
cleanup() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    if [ -n "$WP" ]; then kill "$WP" 2>/dev/null; fi
    if [ -n "$CP" ]; then
        kill -TERM -- "-$CP" 2>/dev/null
        for _ in {1..10}; do kill -0 "$CP" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$CP" 2>/dev/null
        wait "$CP" 2>/dev/null
    fi
    # A label unique to this invocation is mandatory before any stop/remove.
    released=true
    if [ -n "$OWNER" ] && [ "$(timeout 8 sudo -n docker inspect -f '{{index .Config.Labels "c23.owner"}}' "$C" 2>/dev/null)" = "$OWNER" ]; then
        curl --max-time 4 -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_end.txt"
        timeout 15 sudo -n docker logs "$C" > "$OUT/server.log" 2>&1
        timeout 30 sudo -n docker stop --time 10 "$C" >/dev/null 2>&1
        timeout 20 sudo -n docker rm -f "$C" > "$OUT/docker_cleanup.txt" 2>&1
        if [ "$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = true ]; then
            timeout 15 sudo -n docker kill "$C" >> "$OUT/docker_cleanup.txt" 2>&1
            released=false
            [ "$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" != true ] && released=true
        fi
    fi
    if [ "$STARTED" = 1 ]; then
        reason=$(cat "$OUT/STOP_REASON.txt" 2>/dev/null || true)
        append FINISH "$NAME (rc=$rc; ${reason:-normal exit}; container $C released=$released)"
        printf '{"returncode":%s,"finished_unix":%s,"container_released":%s}\n' "$rc" "$(date +%s)" "$released" > "$OUT/FINISH.json"
    fi
    exit "$rc"
}

# Non-GPU, non-schedule-mutating preflight can be run with --preflight-only.
preflight() {
    test -r "$S/allowed_checkpoint.json" || { echo 'BLOCKED: permitted checkpoint path not configured'; return 1; }
    MODEL=$(python3 - "$S/allowed_checkpoint.json" <<'PY'
import json, pathlib, sys
c = json.loads(pathlib.Path(sys.argv[1]).read_text())
p = pathlib.Path(c['path'])
if not p.is_absolute() or not c.get('read_only'):
    raise SystemExit('checkpoint must be an absolute, explicitly read-only path')
if any(x.startswith('arc3-') for x in p.parts) and not c.get('user_authorized_arc3_read_only'):
    raise SystemExit('ARC-3 checkpoint access has not been authorized')
print(p)
PY
    ) || return 1
    test -r "$MODEL/config.json"
    test -r "$S/moe_runner_patched.py"
    test -r "$S/connector_mrv2.py"
    python3 - "$S" "$MODEL" "$D" <<'PY'
import hashlib,json,pathlib,sys
s,m,d=map(pathlib.Path,sys.argv[1:])
receipt=json.loads((s/'stage_manifest.json').read_text())
for name,sha in receipt['files'].items():
    if hashlib.sha256((s/name).read_bytes()).hexdigest()!=sha:
        raise SystemExit('staged source changed: '+name)
targets=json.loads((d/'dev40_targets_20261013.json').read_text())
if len(targets)!=40 or len({tuple(x[:2]) for x in targets})!=40:
    raise SystemExit('dev40 target contract changed')
cfg=json.loads((m/'config.json').read_text())
if cfg.get('text_config',{}).get('num_experts')!=512:
    raise SystemExit('unrecognized checkpoint expert count')
for name in ('eval120_challenges.json','dev40_targets_20261013.json','arcprize_system_prompt.txt','direct_arm.py'):
    want=receipt['direct_inputs'][name]
    if hashlib.sha256((d/name).read_bytes()).hexdigest()!=want:
        raise SystemExit('frozen direct input changed: '+name)
print('C23 CPU preflight passed; no GPU operation performed')
PY
}
if [ "${1:-}" = --preflight-only ]; then preflight; exit; fi

preflight
exec 9>/home/ubuntu/gh200_gpu.lock
flock -n 9 || { echo 'GPU lock occupied; no GPU operation'; exit 75; }
claimed && { echo 'latest ARC-3 event is a claim; no GPU operation'; exit 75; }
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
    echo 'GPU already occupied; no GPU operation'; exit 75
fi
if sudo -n docker inspect "$C" >/dev/null 2>&1; then
    echo 'owned name already exists; refusing to touch it'; exit 75
fi
mkdir "$OUT"
OWNER=$NAME-$(date +%s)-$$
HARD=$(( $(date +%s) + 14400 ))
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
STARTED=1
append START "$NAME (prune12 target logits, q33 MTP3, 6 streams, 4h total cap; $C port $PORT)"
cp "$S/stage_manifest.json" "$S/moe_runner_patched.receipt.json" "$OUT/"
python3 "$S/c23_gh200_guard.py" watch --schedule "$SCHED" --pid "$$" --deadline "$HARD" --reason "$OUT/STOP_REASON.txt" & WP=$!
claimed && exit 75
mkdir -p "$S/cache/vllm"
timeout 60 sudo -n docker run -d --pull never --name "$C" --label "c23.owner=$OWNER" --gpus all --ipc=host --network host --cap-add SYS_PTRACE \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 \
    -e PYTHONPATH=/opt/c23 -e C23_PRUNE_MASK=/opt/c23/prune12.json \
    -v "$MODEL:/models/base:ro" -v "$S:/opt/c23:ro" \
    -v "$S/connector_mrv2.py:$SP/vllm/v1/ple_offload/connector.py:ro" \
    -v "$S/moe_runner_patched.py:$SP/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:ro" \
    -v "$S/cache/vllm:/root/.cache/vllm" \
    "$IMAGE" --model /models/base --tokenizer /models/base --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
    --served-model-name primitive-ai/Qwen3.8-Flash-Next-NVFP4 --distributed-executor-backend mp \
    --max-model-len 139264 --max-num-seqs 6 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
    --enable-chunked-prefill --reasoning-parser qwen3 \
    --limit-mm-per-prompt '{"image":{"count":999,"width":256,"height":256},"video":0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}' --cpu-offload-gb 16 > "$OUT/docker_run.out" 2>&1
T0=$(date +%s)
until curl --max-time 4 -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    claimed && exit 75
    [ "$(( $(date +%s) - T0 ))" -le 2400 ] || exit 1
    [ "$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C")" = true ] || exit 1
    sleep 10
done
curl --max-time 5 -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"
curl --max-time 5 -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_start.txt"
LEFT=$(( HARD - $(date +%s) - 120 ))
[ "$LEFT" -gt 0 ]
DEADLINE=$(( LEFT < 10800 ? LEFT : 10800 ))
setsid python3 "$D/direct_arm.py" --challenges "$D/eval120_challenges.json" --targets "$D/dev40_targets_20261013.json" --out "$OUT" \
    --base-url "http://127.0.0.1:$PORT" --model primitive-ai/Qwen3.8-Flash-Next-NVFP4 --effort xhigh --max-tokens 102400 \
    --attempts 1 --seed-base 20261013 --concurrency 6 --chain-tests --context-tokens 139264 --template "$D/arcprize_system_prompt.txt" \
    --deadline-seconds "$DEADLINE" --save-traces > "$OUT/direct.log" 2>&1 & CP=$!
wait "$CP"
CP=
python3 "$S/c23_gh200_guard.py" coverage --targets "$D/dev40_targets_20261013.json" \
    --records "$OUT/records.jsonl" --output "$OUT/coverage.json"
