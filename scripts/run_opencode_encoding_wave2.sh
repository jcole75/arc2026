#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?panel bundle}
runtime=${2:?runtime bundle}
root=${3:?unique result root}
unit=${4:?own unit}
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$runtime" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
cp "$bundle/PLAN.json" "$root/STARTED.json"
for replicate in 0 1; do
  export ARC_OPENCODE_SAMPLING_SEED=$((20260905 + replicate))
  for encoding in digits border_case punctuation; do
    /bin/bash "$bundle/run_opencode_champion_arm.sh" "$bundle" "$runtime" "$root/$encoding-r$replicate" "$unit" "$encoding"
  done
done
date -Is > "$root/ALL_ARMS_FROZEN"
