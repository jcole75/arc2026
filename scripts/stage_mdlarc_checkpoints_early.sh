#!/usr/bin/env bash
set -euo pipefail

remote=ubuntu@192.222.56.189
remote_run=/lambda/nfs/east-3/arc2026-mdlarc-nvarc-v2-20260902/runs/long_b192_lr4p15e3_e650_seed42
local_root=/media/jcole75/8T/arc2026-mdlarc-checkpoint-progression-20260903
checkpoint_dir="${local_root}/checkpoints"

mkdir -p "${checkpoint_dir}"
exec >> "${local_root}/checkpoint_stage.log" 2>&1

for epoch in 050 100 200 300; do
  checkpoint="model.epoch${epoch}.pt"
  while ! ssh -o BatchMode=yes "${remote}" test -s "${remote_run}/${checkpoint}"; do
    sleep 30
  done

  if [[ ! -s "${checkpoint_dir}/${checkpoint}" ]]; then
    rsync -az --partial \
      "${remote}:${remote_run}/${checkpoint}" \
      "${checkpoint_dir}/${checkpoint}"
  fi

  remote_sha="$(ssh -o BatchMode=yes "${remote}" sha256sum "${remote_run}/${checkpoint}" | awk '{print $1}')"
  local_sha="$(sha256sum "${checkpoint_dir}/${checkpoint}" | awk '{print $1}')"
  if [[ "${remote_sha}" != "${local_sha}" ]]; then
    echo "Hash mismatch for ${checkpoint}" >&2
    exit 2
  fi
  printf '%s  %s\n' "${local_sha}" "${checkpoint}" > "${checkpoint_dir}/${checkpoint}.sha256"
  echo "verified ${checkpoint} ${local_sha} $(date --iso-8601=seconds)"
done

touch "${local_root}/EARLY_CHECKPOINT_STAGE_COMPLETE"
