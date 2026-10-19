#!/usr/bin/env bash
set -Eeuo pipefail

setup=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
root=/lambda/nfs/east-3/arc2026-drm/runs/qwen27_greenblatt_fulltrain_multiseq16_contract_dev16_20260919_v3_server
model=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
container=qwen27-greenblatt-fulltrain-multiseq16-contract-dev16-20260919-v3

mkdir -p "$root"
exec 9>"$setup/gpu.lock"
flock 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  printf 'GPU occupied after lock acquisition\n' >"$root/FAILED"
  exit 70
fi

cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  sudo docker rm -f "$container" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then printf 'rc=%s\n' "$rc" >"$root/FAILED"; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

cat >"$root/SERVER_COMMAND.json" <<'JSON'
{
  "image": "sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d",
  "model": "Qwen3.8-27B-NVFP4",
  "port": 8044,
  "max_model_len": 65536,
  "max_num_seqs": 64,
  "max_num_batched_tokens": 32768,
  "speculative_tokens": 2
}
JSON

sudo mkdir -p /var/cache/arc-qwen38-vllm
sudo docker create --name "$container" --gpus all --ipc=host --network host \
  -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm \
  -v "$model:/models/Qwen3.8-27B-NVFP4:ro" "$image" \
  --model /models/Qwen3.8-27B-NVFP4 --host 127.0.0.1 --port 8044 \
  --max-model-len 65536 --quantization compressed-tensors \
  --served-model-name qwen38-nvfp4 --kv-cache-memory-bytes 42949672960 \
  --enable-prefix-caching --max-num-batched-tokens 32768 --max-num-seqs 64 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  >"$root/container_id"
sudo docker start "$container" >"$root/docker_start.log" 2>&1
for _ in $(seq 1 600); do
  if curl -fsS --max-time 3 http://127.0.0.1:8044/health >/dev/null 2>&1; then
    date -u +%FT%TZ >"$root/READY"
    break
  fi
  [[ $(sudo docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null) == true ]] || {
    sudo docker logs "$container" >"$root/server.log" 2>&1 || true
    tail -100 "$root/server.log"
    exit 71
  }
  sleep 2
done
[[ -f "$root/READY" ]] || exit 72
while [[ ! -f "$root/STOP" ]]; do
  [[ $(sudo docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null) == true ]] || exit 73
  sleep 2
done
sudo docker logs "$container" >"$root/server.log" 2>&1 || true
sudo docker stop --time 30 "$container" >/dev/null
date -u +%FT%TZ >"$root/TERMINAL"
