#!/usr/bin/env bash
set -Eeuo pipefail
unit=arc-opencode-pro-student-alone-20260904.service
staged=/home/ubuntu/arc2026-staged
runs=/lambda/nfs/east-3/arc2026-drm/runs
root=$runs/opencode_pro_student_text_handoff_20260904
bundle=$staged/opencode_pro_text_handoff_bundle_20260904
for _ in $(seq 1 2500); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 60 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
[[ -f "$runs/opencode_pro_student_alone_20260904/STUDENT_ALONE_ARMS_FROZEN" ]]
[[ -f "$runs/opencode_text_handoff_cpu_smoke_20260904/SMOKE_PASS.json" ]]
[[ ! -e "$root" ]]
mkdir "$root"
for replicate in 0 1; do
  /bin/bash "$bundle/run_opencode_text_handoff_arm.sh" "$bundle" \
    "$staged/opencode-pro-collection16-retry1-20260904" "$root/handoff-r$replicate" "$replicate"
done
date -Is > "$root/TEXT_HANDOFF_ARMS_FROZEN"
