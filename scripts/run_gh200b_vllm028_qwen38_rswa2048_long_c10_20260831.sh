#!/usr/bin/env bash
# shellcheck disable=SC2024 # Docker needs sudo; benchmark artifacts are user-owned.
set -Eeuo pipefail

root=/home/ubuntu/arc2026/eval_out/qwen38_vllm028_prefix_sliding_rswa2048_long_c10_gh200b_20260831
stage=/home/ubuntu/arc2026-staged/vllm028-qwen3next-rswa-20260831
prod_name=qwen38-nvfp4-opencode-taskgroup-c30
prod_id=f2bb2da1877bf6d3645960dd4d5fe7b12d38330bfd03976a5b963f5e5b4d5943
prod_model=qwen38-nvfp4
prod_image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
model_src=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
model_dst=/models/Qwen3.8-27B-NVFP4
image_ref=vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14
image_id=sha256:89154ef00dd15368d2b293c167e5cc7dbb521fcfb2fbb77510e0d4df2b820e8f
patched_qwen3_next_sha=8d7756568820a2e0173fe96046ced13665940d950401145d1570151ff1f91fae
runner_sha=ef2700c8d76f70703b61a73c3c1654e501a392255cffeb5045d7d747454ee136
kv_cache_bytes=5368709120
eval_full=qwen38-vllm028-full-long-c10-20260831
eval_rswa=qwen38-vllm028-rswa2048-long-c10-20260831
active_eval=

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

wait_model() {
  local expected=$1
  local deadline=$((SECONDS + 420))
  while (( SECONDS < deadline )); do
    if models_json=$(curl -fsS --max-time 10 http://127.0.0.1:8000/v1/models 2>/dev/null); then
      if python3 -c 'import json,sys; expected=sys.argv[1]; rows=json.load(sys.stdin).get("data",[]); raise SystemExit(0 if len(rows)==1 and rows[0].get("id")==expected else 1)' "$expected" <<<"$models_json"; then
        return 0
      fi
    fi
    if [[ -n ${active_eval:-} ]] && ! sudo docker inspect -f '{{.State.Running}}' "$active_eval" 2>/dev/null | grep -qx true; then
      sudo docker logs "$active_eval" >"$root/${active_eval}.failed.log" 2>&1 || true
      return 1
    fi
    sleep 5
  done
  return 1
}

restore_production() {
  local rc=$?
  trap - EXIT
  set +e
  for name in "$eval_full" "$eval_rswa"; do
    if sudo docker inspect "$name" >/dev/null 2>&1; then
      sudo docker logs "$name" >"$root/${name}.final.log" 2>&1
      sudo docker rm -f "$name" >/dev/null 2>&1
    fi
  done
  active_eval=
  if ! sudo docker inspect -f '{{.State.Running}}' "$prod_name" 2>/dev/null | grep -qx true; then
    sudo docker start "$prod_name" >/dev/null
  fi
  if wait_model "$prod_model"; then
    printf 'restored_unix=%s\nproduction_container=%s\n' "$(date +%s)" "$prod_name" >"$root/PRODUCTION_RESTORED"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw --format=csv,noheader >"$root/gpu_after_restore.csv"
  else
    printf 'restore_failed_unix=%s\n' "$(date +%s)" >"$root/PRODUCTION_RESTORE_FAILED"
    rc=1
  fi
  exit "$rc"
}
trap restore_production EXIT

start_arm() {
  local arm=$1
  local name=$2
  local served=$3
  local rswa_window=$4
  local arm_dir=$root/$arm
  local -a extra=()
  if [[ $rswa_window != none ]]; then
    extra+=(--hf-overrides "{\"rswa_window\":${rswa_window}}")
  fi
  mkdir -p "$arm_dir"
  active_eval=$name
  say "starting $arm server $name"
  sudo docker run -d \
    --name "$name" \
    --gpus all \
    --ipc=host \
    --publish 127.0.0.1:8000:8000 \
    --env VLLM_USE_FLASHINFER_SAMPLER=0 \
    --volume "$model_src:$model_dst:ro" \
    --volume "$stage/qwen3_next.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_next.py:ro" \
    "$image_ref" \
    --model "$model_dst" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name "$served" \
    --quantization compressed-tensors \
    --language-model-only \
    --max-model-len 32768 \
    --max-num-seqs 10 \
    --max-num-batched-tokens 16384 \
    --kv-cache-memory-bytes "$kv_cache_bytes" \
    --attention-backend TRITON_ATTN \
    --no-enable-prefix-caching \
    --generation-config vllm \
    --enforce-eager \
    "${extra[@]}" >"$arm_dir/container.id"
  wait_model "$served"
  sudo docker inspect "$name" >"$arm_dir/container.ready.inspect.json"
  sudo docker logs "$name" >"$arm_dir/server.ready.log" 2>&1
  curl -fsS --max-time 20 http://127.0.0.1:8000/metrics >"$arm_dir/metrics_ready.txt"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw --format=csv,noheader >"$arm_dir/gpu_ready.csv"
  say "running $arm c10, ~4.9K prompt + 16K decode, fixed 5 GiB KV"
  if ! python3 "$stage/run_vllm_rswa_concurrency_frontier.py" \
    --model "$served" \
    --output-dir "$arm_dir/c10" \
    --concurrency 10 \
    --prompt-repeat 135 \
    --max-tokens 16384 \
    --timeout 3600; then
    say "$arm c10 returned a non-PASS result; preserving and continuing"
  fi
  sudo docker inspect -f '{{.State.Running}}' "$name" | grep -qx true
  curl -fsS --max-time 20 http://127.0.0.1:8000/metrics >"$arm_dir/metrics_after.txt" || true
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw --format=csv,noheader >"$arm_dir/gpu_after.csv"
  sudo docker logs "$name" >"$arm_dir/server.final.log" 2>&1
  sudo docker rm -f "$name" >/dev/null
  active_eval=
  sleep 3
}

[[ ! -e $root ]]
mkdir -p "$root"
exec > >(tee -a "$root/run.log") 2>&1
say 'validating exact immutable inputs and idle production ownership'
[[ $(sha256sum "$stage/qwen3_next.py" | awk '{print $1}') == "$patched_qwen3_next_sha" ]]
[[ $(sha256sum "$stage/run_vllm_rswa_concurrency_frontier.py" | awk '{print $1}') == "$runner_sha" ]]
[[ $(sudo docker image inspect "$image_ref" --format '{{.Id}}') == "$image_id" ]]
[[ $(sudo docker inspect -f '{{.Id}}' "$prod_name") == "$prod_id" ]]
[[ $(sudo docker inspect -f '{{.Image}}' "$prod_name") == "$prod_image" ]]
[[ $(sudo docker inspect -f '{{.State.Running}}' "$prod_name") == true ]]
models_json=$(curl -fsS --max-time 20 http://127.0.0.1:8000/v1/models)
python3 -c 'import json,sys; expected=sys.argv[1]; rows=json.load(sys.stdin).get("data",[]); raise SystemExit(0 if len(rows)==1 and rows[0].get("id")==expected else 1)' "$prod_model" <<<"$models_json"
metrics=$(curl -fsS --max-time 20 http://127.0.0.1:8000/metrics)
grep -Eq '^vllm:num_requests_running\{.*\} 0(\.0)?$' <<<"$metrics"
grep -Eq '^vllm:num_requests_waiting\{.*\} 0(\.0)?$' <<<"$metrics"
mapfile -t gpu_pids < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')
[[ ${#gpu_pids[@]} -eq 1 ]]
sudo docker inspect "$prod_name" >"$root/production.before.inspect.json"
sudo docker image inspect "$image_ref" >"$root/vllm028.image.inspect.json"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw --format=csv,noheader >"$root/gpu_before.csv"
cp "$stage/qwen3_next.py" "$stage/run_vllm_rswa_concurrency_frontier.py" "$root/"

say 'stopping only exact idle production container for matched long-horizon boundary test'
sudo docker stop -t 60 "$prod_name" >/dev/null
start_arm full "$eval_full" qwen38-vllm028-full-long-c10 none
start_arm rswa2048 "$eval_rswa" qwen38-vllm028-rswa2048-long-c10 2048

python3 - "$root" <<'PY'
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
full = json.loads((root / "full" / "c10" / "summary.json").read_text())
rswa = json.loads((root / "rswa2048" / "c10" / "summary.json").read_text())
ratio = {
    "completion_tokens_per_second": rswa["completion_tokens_per_second"] / full["completion_tokens_per_second"],
    "wall_seconds": rswa["wall_seconds"] / full["wall_seconds"],
    "kv_usage": rswa["max_sampled_kv_cache_usage_perc"] / full["max_sampled_kv_cache_usage_perc"],
}
clean = full["status"] == rswa["status"] == "PASS" and full["request_errors"] == rswa["request_errors"] == 0
capacity = rswa["max_sampled_running"] >= 10 and float(rswa.get("preemptions_delta") or 0) == 0
resource = ratio["kv_usage"] <= 0.90
advantage = float(full.get("preemptions_delta") or 0) > 0 or ratio["completion_tokens_per_second"] >= 1.05
comparison = {
    "schema_version": "qwen38-vllm028-prefix-sliding-rswa2048-long-c10-v1",
    "status": "PASS" if clean else "FAIL",
    "created_unix": time.time(),
    "kv_cache_memory_bytes": 5368709120,
    "full": full,
    "rswa2048": rswa,
    "ratios": ratio,
    "decision": "ARC_QUALITY_GATE_JUSTIFIED" if clean and capacity and resource and advantage else "NO_PROMOTION",
    "quality_claim": False,
    "test_labels_accessed": False,
}
(root / "COMPARISON.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
print(json.dumps(comparison, sort_keys=True))
PY
touch "$root/BENCHMARK_COMPLETE"
say 'long-horizon boundary test complete; restoring production in EXIT trap'
