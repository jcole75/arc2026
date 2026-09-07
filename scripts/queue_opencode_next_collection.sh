#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-compact-training-20260904.service
pipeline=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_compact_training_pipeline_20260904
bundle=/home/ubuntu/arc2026-staged/opencode-pro-collection-next16-20260904
root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_collection_next16_20260904
own_unit=arc-opencode-pro-collection-next16-20260904.service
for _ in $(seq 1 2200); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 10 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
if [[ ! -f "$pipeline/NEEDS_MORE_VERIFIED_DATA" ]]; then
  echo 'No further collection launched: training admission did not report a data shortfall.'
  exit 0
fi
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
sudo systemd-run --unit=arc-opencode-pro-collection-next16-observer-20260904 --property=User=ubuntu --property=RuntimeMaxSec=7300 /usr/bin/python3 "$bundle/scripts/observe_opencode_publications.py" --run-root "$root" --unit "$own_unit" --output "${root}_publication_observations" --max-seconds 7200
exec /bin/bash "$bundle/scripts/run_opencode_pro_collection16.sh" "$bundle" "$root"
