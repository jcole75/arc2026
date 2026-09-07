#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?development panel bundle}
runtime=${2:?runtime bundle}
root=${3:?unique result root}
unit=${4:?own systemd unit}
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
(cd "$runtime" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
python3 - "$bundle" "$runtime" "$root" <<'PY'
import hashlib,json,sys
from pathlib import Path
bundle,runtime,root=map(Path,sys.argv[1:])
receipt={
  'schema':'opencode-board-encoding-development-start-v1',
  'bundle_sha256':hashlib.sha256((bundle/'SHA256SUMS').read_bytes()).hexdigest(),
  'runtime_sha256':hashlib.sha256((runtime/'SHA256SUMS').read_bytes()).hexdigest(),
  'arm_order':['digits-r0','lowercase-r0','uppercase-r0','digits-r1','lowercase-r1','uppercase-r1'],
  'labels_available_to_runner':False,
  'sampling_seeds':[20260905,20260906],
  'seed_scope':'Same explicit request seed for every task and turn within each replicate; paired across encodings. GPU scheduling may still be nondeterministic.',
  'policy':'original OpenCode champion; board alphabet is the only treatment variable',
}
(root/'STARTED.json').write_text(json.dumps(receipt,indent=2)+'\n')
PY
for replicate in 0 1; do
  export ARC_OPENCODE_SAMPLING_SEED=$((20260905 + replicate))
  for encoding in digits lowercase uppercase; do
    arm="$encoding-r$replicate"
    /bin/bash "$bundle/run_opencode_champion_arm.sh" \
      "$bundle" "$runtime" "$root/$arm" "$unit" "$encoding"
  done
done
date -Is > "$root/ALL_ARMS_FROZEN"
