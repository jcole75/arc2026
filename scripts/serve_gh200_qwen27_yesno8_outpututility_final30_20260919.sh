#!/usr/bin/env bash
set -Eeuo pipefail

run_name=qwen27_selfassess_yesno8_outpututility_final30_seed34_20260919_v1
root=/lambda/nfs/east-3/arc2026-drm/runs/$run_name
predecessor=/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2
setup=/lambda/nfs/east-3/arc2026-drm/runs/arc2_rlvr_setup_20260917_r1
model=/lambda/nfs/east-3/arc2026-drm/qwen38_nvfp4_compare_20260824/models/unsloth-Qwen3.8-27B-NVFP4
image=sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d
container=qwen27-selfassess-yesno8-outpututility-final30-s34

mkdir -p "$root"
while [[ ! -f "$predecessor/TERMINAL" ]]; do sleep 5; done
exec 9>"$setup/gpu.lock"
flock 9
date +%s >"$root/STARTED_UNIX"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  printf 'GPU occupied after lock acquisition\n' >"$root/FAILED"
  exit 70
fi
cleanup() {
  rc=$?
  trap - EXIT INT TERM HUP
  set +e
  sudo docker rm -f "$container" >/dev/null 2>&1 || true
  date +%s >"$root/CLEANUP_UNIX"
  if [[ $rc -eq 0 ]]; then touch "$root/TERMINAL"; else printf 'rc=%s\n' "$rc" >"$root/FAILED"; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM HUP
sudo mkdir -p /var/cache/arc-qwen38-vllm
sudo docker create --name "$container" --gpus all --ipc=host --network host \
  -v /var/cache/arc-qwen38-vllm:/root/.cache/vllm \
  -v "$model:/models/Qwen3.8-27B-NVFP4:ro" "$image" \
  --model /models/Qwen3.8-27B-NVFP4 --host 127.0.0.1 --port 8044 \
  --max-model-len 65536 --quantization compressed-tensors \
  --served-model-name qwen38-nvfp4 --kv-cache-memory-bytes 42949672960 \
  --enable-prefix-caching --max-num-batched-tokens 32768 --max-num-seqs 120 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  >"$root/container_id"
sudo docker start "$container" >"$root/docker_start.log" 2>&1
for _ in $(seq 1 600); do
  if curl -fsS --max-time 3 http://127.0.0.1:8044/health >/dev/null 2>&1; then
    date +%s >"$root/READY_UNIX"
    break
  fi
  [[ $(sudo docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null) == true ]] || exit 71
  sleep 2
done
[[ -f "$root/READY_UNIX" ]] || exit 72
/lambda/nfs/east-3/arc2026-drm/venv/bin/python -u "$root/bundle/run_arc2_self_assess_votes_v1.py" \
  --challenges "$root/bundle/challenges.json" --output-dir "$root/screen" \
  --base-url http://127.0.0.1:8044 --model qwen38-nvfp4 \
  --views identity,r90 --samples-per-view 4 --concurrency 30 \
  --temperature 0.8 --top-p 0.95 --seed 20260934 \
  --request-timeout 1200 --request-retries 1 >"$root/screen.log" 2>&1
test -f "$root/screen/COMPLETE"
