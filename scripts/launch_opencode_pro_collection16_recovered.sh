#!/usr/bin/env bash
set -Eeuo pipefail
bundle=/home/ubuntu/arc2026-staged/opencode-pro-collection16-retry1-20260904
root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_collection16_20260904
previous=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_phase0_recovery1_20260904
[[ -f "$previous/PHASE0_COMPLETE" ]]
[[ "$(sha256sum "$previous/pilot/corpus/SHA256SUMS" | cut -d' ' -f1)" == 7a764342089bfa46b9235fb7ff444c0f6a8bd0bd9f2b66f2fb2d3a25586c8a64 ]]
(cd "$previous/pilot/corpus" && sha256sum -c --quiet SHA256SUMS)
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ "$(systemctl show arc-opencode-pro-phase0-retry1-20260904.service -p ActiveState --value)" == failed ]]
sudo systemd-run --unit=arc-opencode-pro-collection16-observer-retry1-20260904 --property=User=ubuntu --property=RuntimeMaxSec=7300 /usr/bin/python3 "$bundle/scripts/observe_opencode_publications.py" --run-root "$root" --unit arc-opencode-pro-collection16-retry1-20260904.service --output "${root}_publication_observations" --max-seconds 7200
exec /bin/bash "$bundle/scripts/run_opencode_pro_collection16.sh" "$bundle" "$root"
