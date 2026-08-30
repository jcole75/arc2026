#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/arc2026

./scripts/download_hf_snapshot_pinned.sh \
  Qwen/Qwen3-Coder-30B-A3B-Instruct \
  b2cff646eb4bb1d68355c01b18ae02e7cf42d120 \
  /lambda/nfs/east-3/arc2026-drm/models/Qwen3-Coder-30B-A3B-Instruct-b2cff646

./scripts/download_hf_snapshot_pinned.sh \
  Qwen/Qwen3.6-35B-A3B \
  995ad96eacd98c81ed38be0c5b274b04031597b0 \
  /lambda/nfs/east-3/arc2026-drm/models/Qwen3.6-35B-A3B-995ad96e
