#!/usr/bin/env bash
set -Eeuo pipefail

root=/lambda/nfs/east-3/arc2026-drm
setup=$root/runs/arc2_rlvr_setup_20260917_r1
work=$root/runs/rlvr48_nvfp4_lora_probe_20260922
model=$root/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
adapter=$root/runs/arc2_rlvr_harness_dense_r22_20260921/work/campaign/update_048/policy_adapter
image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
container=rlvr48-nvfp4-lora-probe-20260922
python=$setup/venv-lego/bin/python

mkdir "$work"
exec >"$work/pipeline.log" 2>&1
exec 9>"$setup/gpu.lock"
flock 9
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo "GPU occupied after shared lock" >"$work/FAILED"
  exit 70
fi
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  sudo docker rm -f "$container" >/dev/null 2>&1 || true
  if [[ $rc -ne 0 ]]; then printf 'rc=%s\n' "$rc" >"$work/FAILED"; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP

echo starting_server >"$work/PHASE"
sudo mkdir -p /var/cache/arc-qwen38-vllm
sudo docker create --name "$container" --gpus all --ipc=host --network host \
  -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm \
  -v "$model:/models/Qwen3.8-27B-NVFP4:ro" \
  -v "$adapter:/models/checkpoint48-adapter:ro" \
  "$image" \
  --model /models/Qwen3.8-27B-NVFP4 --host 127.0.0.1 --port 8044 \
  --max-model-len 65536 --quantization compressed-tensors \
  --served-model-name qwen38-nvfp4 --kv-cache-memory-bytes 42949672960 \
  --enable-prefix-caching --max-num-batched-tokens 32768 --max-num-seqs 15 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --enable-lora --max-lora-rank 32 --max-loras 1 \
  --lora-modules checkpoint_48=/models/checkpoint48-adapter \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  >"$work/container_id"
sudo docker start "$container" >"$work/docker_start.log" 2>&1
for _ in $(seq 1 600); do
  if curl -fsS --max-time 3 http://127.0.0.1:8044/health >/dev/null 2>&1; then
    date -u +%FT%TZ >"$work/READY"
    break
  fi
  [[ $(sudo docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null) == true ]] || {
    sudo docker logs "$container" >"$work/server.log" 2>&1 || true
    exit 71
  }
  sleep 2
done
[[ -f "$work/READY" ]] || exit 72
echo benchmarking >"$work/PHASE"
timeout 1800 "$python" /tmp/probe_rlvr48_nvfp4_lora_20260922.py
sudo docker logs "$container" >"$work/server.log" 2>&1 || true
echo complete >"$work/PHASE"
