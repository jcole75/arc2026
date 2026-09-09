#!/usr/bin/env bash
set -Eeuo pipefail

bundle=${1:?bundle path required}
run_root=${2:?NFS run root required}
runtime=${3:?frozen runtime path required}
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
server=qwen38-reasoning-code-handoff14-20260907
image=vllm/vllm-openai:v0.27.1
model=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
cache=/lambda/nfs/east-3/arc2026-drm/cache/vllm-qwen38-failure-replay14-20260907
runner_sha=c208580515382bf8cc9bcd4555239145c1eb59b0a1f5bdd90901a6c7feafb449
runtime_sha=4d22db28e6ff9f3ebbb2d8957eedc3ebd2dbc2a6ce6c1980e334ea866d5f60e4
budget=900
cleanup_budget=30
proxy_pid=
server_created=false
server_stopped=false
run_rc=1

mkdir -p "$run_root"

cleanup() {
  rc=$?
  trap - EXIT
  # Stop the model first so v50 observes upstream cancellation before the
  # capture proxy is closed.  Never stop an unrelated container/process.
  if [[ "$server_created" == true && "$server_stopped" != true ]]; then
    sudo -n docker stop --time 25 "$server" >"$run_root/server_stop.txt" 2>&1 || true
    server_stopped=true
  fi
  if [[ -n "$proxy_pid" ]]; then
    kill -TERM "$proxy_pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "$proxy_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$proxy_pid" 2>/dev/null || true
    wait "$proxy_pid" 2>/dev/null || true
    proxy_pid=
  fi
  if [[ "$server_created" == true ]]; then
    sudo -n docker logs "$server" >"$run_root/server.log" 2>&1 || true
    sudo -n docker inspect "$server" >"$run_root/container_inspect_terminal.json" 2>/dev/null || true
    sudo -n docker rm "$server" >"$run_root/server_remove.txt" 2>&1 || true
  fi
  nvidia-smi -q -x >"$run_root/GPU_AFTER.xml" 2>&1 || true
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader >"$run_root/GPU_AFTER_COMPUTE_APPS.csv" 2>&1 || true
  date -Is >"$run_root/CLEANUP_COMPLETE"
  printf '%s\n' "$run_rc" >"$run_root/RUNNER_EXIT_CODE"
  if [[ "$rc" == 0 && "$run_rc" == 0 && -f "$run_root/results/HANDOFF_COMPLETE" ]]; then
    date -Is >"$run_root/COMPLETED"
  else
    {
      printf 'launcher_exit=%s\n' "$rc"
      printf 'runner_exit=%s\n' "$run_rc"
      printf 'server_stopped=%s\n' "$server_stopped"
    } >"$run_root/FAILED"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

[[ -d "$bundle" && -d "$runtime" ]]
mountpoint -q /lambda/nfs/east-3
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$runtime" && sha256sum -c --quiet SHA256SUMS)
[[ "$(sha256sum "$bundle/run_opencode_reasoning_code_handoff.py" | awk '{print $1}')" == "$runner_sha" ]]
[[ "$(sha256sum "$runtime/SHA256SUMS" | awk '{print $1}')" == "$runtime_sha" ]]
[[ -x "$python" && -x /usr/bin/bwrap ]]
[[ -d "$model" && -s "$model/config.json" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
[[ -z "$(sudo -n docker ps --filter name="^/${server}$" --format '{{.Names}}')" ]]
if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo 'port 8000 already in use' >&2; exit 2
fi
if curl -fsS --max-time 3 http://127.0.0.1:8001/health >/dev/null 2>&1; then
  echo 'port 8001 already in use' >&2; exit 2
fi
[[ ! -e "$run_root/run" ]]
mkdir "$run_root/run"
run_root="$run_root/run"
cp "$bundle/PLAN.json" "$run_root/PLAN.json"
cp "$bundle/SHA256SUMS" "$run_root/BUNDLE_SHA256SUMS"
cp "$runtime/SHA256SUMS" "$run_root/RUNTIME_SHA256SUMS"
started=$(date +%s.%N)
printf '%s\n' "$started" >"$run_root/GLOBAL_STARTED_UNIX"
printf '%s\n' "$(date -Is)" >"$run_root/STARTED"
cat >"$run_root/EXECUTION_SETTINGS.json" <<JSON
{"schema":"opencode-reasoning-code-handoff-execution-v1","server_image":"$image","model":"$model","served_model":"qwen38-nvfp4-base","lora":false,"context_tokens":65536,"max_num_seqs":30,"max_num_batched_tokens":32768,"kv_cache_memory_bytes":55834574848,"speculative_config":{"method":"mtp","num_speculative_tokens":2},"concurrency":14,"budget_seconds":$budget,"cleanup_budget_seconds":$cleanup_budget,"started_before_server_start":true,"started_before_cold_server":false,"warm_cache_reused":true,"warm_cache_path":"$cache","prior_arm":"repair_think4k","handoff_arm":"code_handoff","max_tokens":8192,"thinking_token_budget":0,"enable_thinking":false,"same_frozen_seed":true,"query_inputs_visible":true,"query_inputs_executed":false,"query_outputs_available":false}
JSON
nvidia-smi -q -x >"$run_root/GPU_BEFORE.xml"
printf '%s\n' "$server" >"$run_root/SERVER_CONTAINER_NAME"

mkdir -p "$cache"
sudo -n docker run -d --name "$server" --gpus all --ipc=host --network host \
  -v "$model:/models/base:ro" -v "$cache:/root/.cache/vllm" \
  --label arc.study=opencode-reasoning-code-handoff14-20260907 \
  "$image" --model /models/base --host 0.0.0.0 --port 8000 \
  --quantization compressed-tensors --served-model-name qwen38-nvfp4-base \
  --reasoning-parser qwen3 --max-model-len 65536 \
  --kv-cache-memory-bytes 55834574848 --enable-prefix-caching --language-model-only \
  --max-num-batched-tokens 32768 --max-num-seqs 30 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' >"$run_root/container_id.txt"
server_created=true
sudo -n docker inspect "$server" >"$run_root/container_inspect.json"
ready=false
for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=true; break; fi
  [[ "$(sudo -n docker inspect --format '{{.State.Running}}' "$server" 2>/dev/null || true)" == true ]]
  sleep 2
done
[[ "$ready" == true ]]
curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models >"$run_root/server_models.json"
python3 - "$run_root/server_models.json" <<'PY'
import json,sys
assert [m['id'] for m in json.load(open(sys.argv[1]))['data']] == ['qwen38-nvfp4-base']
PY
curl -fsS --max-time 10 http://127.0.0.1:8000/metrics >"$run_root/server_metrics_start.txt" || true

"$python" -u "$runtime/scripts/capture_openai_http_traffic.py" \
  --listen-host 127.0.0.1 --listen-port 8001 --upstream-host 127.0.0.1 --upstream-port 8000 \
  --capture-root "$run_root/capture" >"$run_root/proxy.log" 2>&1 &
proxy_pid=$!
for _ in $(seq 1 60); do
  grep -q capture_proxy_ready "$run_root/proxy.log" && break
  kill -0 "$proxy_pid" 2>/dev/null || exit 3
  sleep 1
done
grep -q capture_proxy_ready "$run_root/proxy.log"
printf '%s\n' "$(date -Is)" >"$run_root/CAPTURE_PROXY_READY"

elapsed=$(python3 - "$started" <<'PY'
import sys,time
print(time.time()-float(sys.argv[1]))
PY
)
runner_window=$(python3 - "$started" "$budget" <<'PY'
import sys,time
remaining=float(sys.argv[2])-(time.time()-float(sys.argv[1]))
print(max(1,int(remaining)))
PY
)
if [[ "$runner_window" -le "$cleanup_budget" ]]; then
  echo "cold server startup consumed the diagnostic budget" >&2
  run_rc=124
  exit 124
fi
printf '%s\n' "$elapsed" >"$run_root/SERVER_STARTUP_SECONDS"
printf '%s\n' "$runner_window" >"$run_root/OUTER_RUNNER_TIMEOUT_SECONDS"
set +e
timeout --signal=TERM --kill-after=5 "$runner_window" \
  env PYTHONPATH="$runtime" ARC_DIRECT_SAMPLING_SEED_OFFSET=0 \
  "$python" -u "$bundle/run_opencode_reasoning_code_handoff.py" \
    --runtime "$runtime" --cohort "$bundle/handoff.json" --root "$run_root/results" \
    --base-url http://127.0.0.1:8001 --model-id qwen38-nvfp4-base \
    --started-unix "$started" --budget "$budget" --concurrency 14 --bwrap-bin /usr/bin/bwrap \
    >"$run_root/replay.log" 2>&1
run_rc=$?
set -e
printf '%s\n' "$run_rc" >"$run_root/GENERATION_EXIT_CODE"
# Cleanup trap writes CLEANUP_COMPLETE and then COMPLETED/FAILED only after the
# model server and capture proxy have actually been shut down.
exit "$run_rc"
