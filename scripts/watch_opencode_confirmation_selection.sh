#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen selection bundle}
archive=/media/jcole75/8T/arc2026-runs
units=(arc-opencode-pro-27b-gate-watch-20260904.service arc-opencode-pro-student-gate-watch-20260904.service arc-opencode-pro-escalation-gate-watch-20260904.service arc-opencode-pro-27b-fallback-gate-watch-20260904.service)
for _ in $(seq 1 3500); do
  ready=true
  for unit in "${units[@]}"; do
    state=$(systemctl --user show "$unit" -p ActiveState --value)
    [[ "$state" != failed ]]
    if [[ "$state" != inactive ]]; then ready=false; fi
  done
  if [[ "$ready" == true ]]; then break; fi
  sleep 60
done
[[ "$ready" == true ]]
for unit in "${units[@]}"; do
  [[ "$(systemctl --user show "$unit" -p Result --value)" == success ]]
done
mountpoint -q /media/jcole75/8T
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
/home/jcole75/arc2026/.venv/bin/python "$bundle/select_opencode_confirmation_candidate.py" \
  --teacher "$archive/opencode-pro-27b-development-20260904" \
  --student "$archive/opencode-pro-student-development-20260904" \
  --escalation "$archive/opencode-pro-escalation-development-20260904" \
  --fallback "$archive/opencode-pro-27b-fallback-development-20260904" \
  --plan "$bundle/opencode_pro_confirmation_gate_20260904.json" \
  --output "$archive/opencode_pro_confirmation_candidate_20260904.json"
