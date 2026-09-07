#!/usr/bin/env bash
set -Eeuo pipefail
predecessor=arc-opencode-pro-phase0-retry1-20260904.service
previous=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_phase0_retry1_20260904
bundle=/home/ubuntu/arc2026-staged/opencode-pro-collection16-20260904
root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_collection16_20260904
for _ in $(seq 1 360); do
  state=$(systemctl show "$predecessor" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 15 ;; *) break ;; esac
done
[[ "$(systemctl show "$predecessor" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$predecessor" -p Result --value)" == success ]]
[[ -f "$previous/PHASE0_COMPLETE" && ! -f "$previous/FAILED" ]]
(cd "$previous/pilot/corpus" && sha256sum -c --quiet SHA256SUMS)
python3 - "$previous/pilot/corpus/summary.json" "$bundle/collection_manifest.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1])); plan=json.load(open(sys.argv[2]))
assert x['status']=='PASS' and x['counts']['selected_examples']>=1
assert x['counts']['selected_full_pass_examples']>=1
assert not set(x['inputs']['task_ids']) & set(plan['task_ids'])
PY
sudo systemd-run --unit=arc-opencode-pro-collection16-observer-20260904 \
  --property=User=ubuntu --property=RuntimeMaxSec=7300 \
  /usr/bin/python3 "$bundle/scripts/observe_opencode_publications.py" \
  --run-root "$root" --unit arc-opencode-pro-collection16-20260904.service \
  --output "${root}_publication_observations" --max-seconds 7200
exec /bin/bash "$bundle/scripts/run_opencode_pro_collection16.sh" "$bundle" "$root"
