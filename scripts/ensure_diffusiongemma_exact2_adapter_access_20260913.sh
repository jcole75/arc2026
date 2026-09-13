#!/usr/bin/env bash
# Keep the final root-written adapter readable by the unprivileged frozen queues.
set -euo pipefail

root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_diffusiongemma_direct_eos_exact2_4ep_20260913
adapter=$root/train_run/adapter-epoch-04/adapter_model.safetensors
receipt=$root/ADAPTER_ACCESS_READY

test ! -e "$receipt"
for ((attempt=0; attempt<14400; attempt++)); do
  if [[ -f "$root/QUEUE_BLOCKED" ]]; then
    printf '%s trainer blocked before adapter access could be confirmed\n' "$(date -Is)" >&2
    exit 1
  fi
  if [[ -f "$adapter" ]]; then
    # NFS does not support POSIX ACLs here; a group-specific read grant works.
    if [[ "$(stat -c '%G:%a' "$adapter")" != ubuntu:640 ]]; then
      sudo -n chgrp ubuntu "$adapter"
      sudo -n chmod 640 "$adapter"
    fi
    test -r "$adapter"
    if [[ -f "$root/QUEUE_TERMINAL" ]]; then
      digest=$(sha256sum "$adapter" | cut -d' ' -f1)
      printf '%s %s %s\n' "$(date -Is)" "$digest" "$adapter" > "$receipt"
      exit 0
    fi
  fi
  sleep 1
done
printf '%s adapter access wait expired\n' "$(date -Is)" >&2
exit 1
