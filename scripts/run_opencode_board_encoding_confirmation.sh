#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?confirmation bundle}
runtime=${2:?frozen runtime}
root=${3:?unique result root}
unit=${4:?own systemd unit}
encoding=${5:?selected development encoding}
[[ "$encoding" == lowercase || "$encoding" == uppercase ]]
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$runtime" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
printf '%s\n' "$encoding" > "$root/SELECTED_ENCODING"
for replicate in 0 1; do
  export ARC_OPENCODE_SAMPLING_SEED=$((20260905 + replicate))
  for treatment in digits "$encoding"; do
    /bin/bash "$bundle/run_opencode_champion_arm.sh" "$bundle" "$runtime" \
      "$root/$treatment-r$replicate" "$unit" "$treatment"
  done
done
date -Is > "$root/ALL_ARMS_FROZEN"
