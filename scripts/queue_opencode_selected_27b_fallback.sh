#!/usr/bin/env bash
set -Eeuo pipefail
staged=/home/ubuntu/arc2026-staged
runs=/lambda/nfs/east-3/arc2026-drm/runs
previous=arc-opencode-pro-selected-escalation-20260904.service
root=$runs/opencode_pro_selected_27b_fallback_20260904
gate=$runs/opencode_pro_development_after_repair_20260904/27B_GATE_COMPLETE.json
bundle=$staged/opencode_pro_27b_fallback_bundle_20260904
unit=arc-opencode-pro-selected-27b-fallback-20260904.service
for _ in $(seq 1 3100); do
  state=$(systemctl show "$previous" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 60 ;; *) break ;; esac
done
[[ "$(systemctl show "$previous" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$previous" -p Result --value)" == success ]]
selected=$(python3 - "$gate" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['status']=='27B_DEVELOPMENT_GATE_COMPLETE'
checkpoint=r['selected_checkpoint'];assert checkpoint in (None,'7','14')
print(checkpoint or 'none')
PY
)
[[ ! -e "$root" ]]
mkdir "$root"
cp "$gate" "$root/SELECTION_RECEIPT.json"
if [[ "$selected" == none ]]; then date -Is > "$root/SKIPPED_NO_QUALIFYING_27B_CHECKPOINT"; exit 0; fi
adapter=$runs/opencode_pro_targeted_repair_pipeline_20260904/training/checkpoint-$selected/adapter
for replicate in 0 1; do
  /bin/bash "$bundle/run_opencode_escalation_arm.sh" "$bundle" \
    "$staged/opencode-pro-collection16-retry1-20260904" "$root/fallback-r$replicate" "$replicate" "$unit" "$adapter" teacher27b
done
date -Is > "$root/FALLBACK_ARMS_FROZEN"
