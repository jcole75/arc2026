#!/bin/bash
# Shared C23b/C23d implementation. Queue only the q33a/q33b0/q33b/q33c wrappers.
# Checkpoint/connector access is exclusively read-only; every writable mount,
# source patch, cache and output belongs to ARC-2. Never run manually on a claim.
set -Eeuo pipefail
umask 022
MODE=${1:?capture, prune25, prune50 or prune375 required}; shift
D=/home/ubuntu/arc2026-staged/direct_gh200_20261002
S=/home/ubuntu/arc2026-staged/memhole/c23b_20261015
SCHED=/home/ubuntu/GH200_SCHEDULE.md
A=/lambda/nfs/east-3/arc2026-drm
CAPTURE=$A/runs/flashnext_routing_capture_c23b_20261015
SP=/usr/local/lib/python3.12/dist-packages
IMAGE=vllm/vllm-openai@sha256:3b0e188ffceb3d07e09c3cb5215433a0020eacf02d7f882ed3a8bfd15454477e
CP='' WP='' OWNER='' STARTED=0 MASK_SHA='' MASK=''
case "$MODE" in
    capture) NAME=flashnext_routing_capture_c23b_20261015; C=memhole-c23b-routing; PORT=18083; WALL=4500; PATCH=moe_runner_capture.py ;;
    prune25) NAME=direct_xhigh_a1_flashnext_prune25_dev40_c23b_20261015; C=memhole-c23b-prune25; PORT=18086; WALL=12600; PATCH=moe_runner_pruned.py; TAG=25 ;;
    prune50) NAME=direct_xhigh_a1_flashnext_prune50_dev40_c23b_20261015; C=memhole-c23b-prune50; PORT=18084; WALL=12600; PATCH=moe_runner_pruned.py; TAG=50 ;;
    prune375) NAME=direct_xhigh_a1_flashnext_prune375_dev40_c23b_20261015; C=memhole-c23b-prune375; PORT=18085; WALL=12600; PATCH=moe_runner_pruned.py; TAG=375 ;;
    *) echo 'unknown C23b mode'; exit 2 ;;
esac
OUT=$A/runs/$NAME
claimed() { python3 "$S/c23_gh200_guard.py" claimed "$SCHED"; }
append() { printf -- '- %s ARC-2: %s %s\n' "$(TZ=America/Chicago date '+%F %H:%M:%S %Z')" "$1" "$2" >> "$SCHED"; }

preflight() {
    MODEL=$(python3 - "$S" "$D" "$MODE" <<'PY'
import hashlib,json,pathlib,sys
s,d=map(pathlib.Path,sys.argv[1:3]); mode=sys.argv[3]
receipt=json.loads((s/'stage_manifest.json').read_text())
for name,want in receipt['files'].items():
    if hashlib.sha256((s/name).read_bytes()).hexdigest()!=want:
        raise SystemExit('staged source/input changed: '+name)
c=json.loads((s/'allowed_checkpoint.json').read_text())
model=pathlib.Path(c['path'])
if str(model)!='/home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c' or not c.get('read_only') or not c.get('user_authorized_arc3_read_only'):
    raise SystemExit('expected the expressly authorized read-only q33 checkpoint')
if hashlib.sha256((model/'config.json').read_bytes()).hexdigest()!=receipt['checkpoint_config_sha256']:
    raise SystemExit('checkpoint config changed')
cfg=json.loads((model/'config.json').read_text())['text_config']
if (cfg['num_experts'],cfg['num_hidden_layers'],cfg['num_experts_per_tok'])!=(512,48,10) or not cfg.get('norm_topk_prob',True):
    raise SystemExit('checkpoint architecture changed')
names=['direct_arm.py','arcprize_system_prompt.txt']
if mode!='capture':
    names += ['eval120_challenges.json','dev40_targets_20261013.json']
    targets=json.loads((d/'dev40_targets_20261013.json').read_text())
    if len(targets)!=40 or len({tuple(x[:2]) for x in targets})!=40:
        raise SystemExit('dev40 target contract changed')
for name in names:
    if hashlib.sha256((d/name).read_bytes()).hexdigest()!=receipt['direct_inputs'][name]:
        raise SystemExit('frozen q33 input changed: '+name)
print(model)
PY
    ) || return 1
    if [ "$MODE" != capture ]; then
        test -r "$CAPTURE/FINISH.json" || { echo 'BLOCKED: q33a has no terminal receipt'; return 1; }
        python3 - "$CAPTURE/FINISH.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
if r['returncode']!=0 or not r['container_released']:
    raise SystemExit('q33a did not finish successfully and release its container')
PY
        read -r MASK MASK_SHA < <(python3 "$S/c23_flashnext_routing.py" check-mask --directory "$CAPTURE/masks" --tag "$TAG")
        test -n "$MASK_SHA"
        python3 - "$CAPTURE/masks/READY.json" "$S/stage_manifest.json" <<'PY'
import hashlib,json,sys
ready=json.load(open(sys.argv[1]))
if ready['provenance']['stage_manifest_sha256']!=hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest():
    raise SystemExit('mask was captured with a different staged implementation')
PY
    fi
    echo "C23b CPU preflight passed: $MODE (no GPU operation)"
}
if [ "${1:-}" = --preflight-only ]; then preflight; exit; fi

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
    released=false
    if [ -n "$OWNER" ]; then
        identity=$(timeout 8 sudo -n docker inspect -f '{{index .Config.Labels "c23b.owner"}}' "$C" 2>/dev/null)
        if [ "$identity" = "$OWNER" ]; then
            # Release GPU first. Logs/receipts do not extend claim response time.
            timeout 25 sudo -n docker stop --time 10 "$C" > "$OUT/docker_stop.txt" 2>&1
            running=$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)
            if [ "$running" != false ]; then
                timeout 15 sudo -n docker kill "$C" >> "$OUT/docker_stop.txt" 2>&1
                running=$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)
            fi
            [ "$running" = false ] && released=true
            timeout 15 sudo -n docker logs "$C" > "$OUT/server.log" 2>&1
            timeout 15 sudo -n docker rm "$C" > "$OUT/docker_cleanup.txt" 2>&1
        fi
    fi
    if [ "$STARTED" = 1 ]; then
        reason=$(cat "$OUT/STOP_REASON.txt" 2>/dev/null || true)
        append FINISH "$NAME (rc=$rc; ${reason:-normal exit}; container $C released=$released)"
        printf '{"returncode":%s,"finished_unix":%s,"container_released":%s}\n' "$rc" "$(date +%s)" "$released" > "$OUT/FINISH.json"
    fi
    exit "$rc"
}

preflight
exec 9>/home/ubuntu/gh200_gpu.lock
flock -n 9 || { echo 'GPU lock occupied; no GPU operation'; exit 75; }
claimed && { echo 'latest ARC-3 reservation is a claim; no GPU operation'; exit 75; }
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit 75
if [ -n "$GPU_PIDS" ]; then echo 'GPU already occupied; no GPU operation'; exit 75; fi
if sudo -n docker inspect "$C" >/dev/null 2>&1; then echo 'owned name exists; refusing to touch it'; exit 75; fi
mkdir "$OUT"
OWNER=$NAME-$(date +%s)-$$
START=$(date +%s)
# The 180-second cleanup reserve is inside the requested total wall cap.
HARD=$(( START + WALL - 180 ))
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
STARTED=1
append START "$NAME ($MODE; q33 MTP3; 6 streams; total wall cap ${WALL}s including cleanup; $C port $PORT)"
cp "$S/stage_manifest.json" "$OUT/"
python3 "$S/c23_gh200_guard.py" watch --schedule "$SCHED" --pid "$$" --deadline "$HARD" --reason "$OUT/STOP_REASON.txt" & WP=$!
EXTRA=()
MOUNTS=()
if [ "$MODE" = capture ]; then
    mkdir "$OUT/routing"
    printf '{"split":"off"}\n' > "$OUT/routing/control.json"
    chmod 777 "$OUT/routing"
    chmod 666 "$OUT/routing/control.json"
    EXTRA+=(--enforce-eager --no-enable-prefix-caching)
    MOUNTS+=(-e C23_ROUTING_DIR=/capture -v "$OUT/routing:/capture")
else
    cp "$MASK" "$OUT/mask.json"
    cp "$CAPTURE/masks/READY.json" "$OUT/capture_masks_READY.json"
    MOUNTS+=(-e C23_PRUNE_MASK=/opt/mask.json -e "C23_PRUNE_SHA256=$MASK_SHA" -v "$OUT/mask.json:/opt/mask.json:ro")
fi
mkdir -p "$S/cache/$MODE/vllm" "$S/cache/$MODE/general"
claimed && exit 75
timeout 60 sudo -n docker run -d --pull never --name "$C" --label "c23b.owner=$OWNER" --gpus all --ipc=host --network host --cap-add SYS_PTRACE \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800 -e PYTHONPATH=/opt/c23b \
    -e XDG_CACHE_HOME=/cache -e HF_HOME=/cache/huggingface -e TORCH_HOME=/cache/torch -e CUDA_CACHE_PATH=/cache/cuda \
    -v "$MODEL:/models/base:ro" -v "$S:/opt/c23b:ro" \
    -v "$S/connector_mrv2.py:$SP/vllm/v1/ple_offload/connector.py:ro" \
    -v "$S/$PATCH:$SP/vllm/model_executor/layers/fused_moe/runner/moe_runner.py:ro" \
    -v "$S/cache/$MODE/vllm:/root/.cache/vllm" -v "$S/cache/$MODE/general:/cache" \
    "${MOUNTS[@]}" "$IMAGE" \
    --model /models/base --tokenizer /models/base --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
    --served-model-name primitive-ai/Qwen3.8-Flash-Next-NVFP4 --distributed-executor-backend mp \
    --max-model-len 139264 --max-num-seqs 6 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
    --enable-chunked-prefill --reasoning-parser qwen3 \
    --limit-mm-per-prompt '{"image":{"count":999,"width":256,"height":256},"video":0}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}' --cpu-offload-gb 16 \
    "${EXTRA[@]}" > "$OUT/docker_run.out" 2>&1
T0=$(date +%s)
until curl --max-time 4 -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    claimed && exit 75
    [ "$(( $(date +%s) - T0 ))" -le 2400 ] || exit 1
    [ "$(timeout 8 sudo -n docker inspect -f '{{.State.Running}}' "$C")" = true ] || exit 1
    sleep 10
done
curl --max-time 5 -sf "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json"
curl --max-time 5 -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_start.txt"
LEFT=$(( HARD - $(date +%s) - 90 ))
[ "$LEFT" -gt 120 ]
if [ "$MODE" = capture ]; then
    setsid python3 "$S/c23_flashnext_capture_driver.py" --stage "$S" --direct "$D" --out "$OUT" \
        --port "$PORT" --deadline "$(( HARD - 90 ))" > "$OUT/capture.log" 2>&1 & CP=$!
else
    DEADLINE=$(( LEFT < 10800 ? LEFT : 10800 ))
    setsid python3 "$D/direct_arm.py" --challenges "$D/eval120_challenges.json" --targets "$D/dev40_targets_20261013.json" --out "$OUT" \
        --base-url "http://127.0.0.1:$PORT" --model primitive-ai/Qwen3.8-Flash-Next-NVFP4 --effort xhigh --max-tokens 102400 \
        --attempts 1 --seed-base 20261013 --concurrency 6 --chain-tests --context-tokens 139264 --template "$D/arcprize_system_prompt.txt" \
        --deadline-seconds "$DEADLINE" --save-traces > "$OUT/direct.log" 2>&1 & CP=$!
fi
wait "$CP"
CP=
curl --max-time 5 -sf "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_end.txt"
if [ "$MODE" != capture ]; then
    python3 "$S/c23_gh200_guard.py" coverage --targets "$D/dev40_targets_20261013.json" \
        --records "$OUT/records.jsonl" --output "$OUT/coverage.json"
    python3 - "$OUT/coverage.json" <<'PY'
import json,sys
if not json.load(open(sys.argv[1]))['complete']:
    raise SystemExit('dev40 coverage incomplete; accuracy gate remains unscored')
PY
fi
