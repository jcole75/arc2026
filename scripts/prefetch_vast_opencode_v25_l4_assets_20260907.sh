#!/usr/bin/env bash
# Preparation clock is separate from the startup-inclusive solver clock.
set -Eeuo pipefail
root=${V25_VAST_ROOT:-/workspace/opencode-v25-vast-l4x4-smoke-20260907}
models=/workspace/models
model=$models/Qwen3.8-27B-UD-Q4_K_XL.gguf
url=https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/f4480441d4fb4fe2e283c5d1e05d230195afd939/Qwen3.8-27B-UD-Q4_K_XL.gguf
expected_sha=bee238bbeb3dc0a34bde4d0dedbaee1f98c009e8bb4226f03070054c12fb1372
expected_bytes=17923394624
mkdir -p "$root" "$models"
date -u +%FT%TZ > "$root/ASSET_SETUP_STARTED"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader > "$root/setup-gpus.csv"
test "$(wc -l < "$root/setup-gpus.csv")" -eq 4
test "$(grep -c 'NVIDIA L4' "$root/setup-gpus.csv")" -eq 4
df -h /workspace > "$root/setup-storage.txt"
if [[ ! -f "$model" ]]; then
  curl --fail --location --retry 3 --retry-delay 5 --connect-timeout 30 --max-time 1200 \
    --continue-at - --output "$model.part" "$url" > "$root/model-download.log" 2>&1
  test "$(stat -c %s "$model.part")" -eq "$expected_bytes"
  printf '%s  %s\n' "$expected_sha" "$model.part" | sha256sum -c -
  mv "$model.part" "$model"
fi
test "$(stat -c %s "$model")" -eq "$expected_bytes"
printf '%s  %s\n' "$expected_sha" "$model" | sha256sum -c -
printf '%s  %s\n' "$expected_sha" "$model" > "$root/MODEL_SHA256SUM"
date -u +%FT%TZ > "$root/ASSET_SETUP_COMPLETE"
