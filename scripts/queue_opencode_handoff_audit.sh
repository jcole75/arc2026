#!/usr/bin/env bash
set -Eeuo pipefail
staged=/home/ubuntu/arc2026-staged
root=/lambda/nfs/east-3/arc2026-drm/runs/opencode_pro_student_text_handoff_20260904
unit=arc-opencode-pro-text-handoff-20260904.service
for _ in $(seq 1 2800); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  case "$state" in active|activating|deactivating) sleep 60 ;; *) break ;; esac
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
[[ -f "$root/TEXT_HANDOFF_ARMS_FROZEN" ]]
code=$staged/opencode-handoff-audit-20260904
(cd "$code" && sha256sum -c --quiet SHA256SUMS)
for replicate in 0 1; do
  /lambda/nfs/east-3/arc2026-drm/venv/bin/python "$code/audit_opencode_text_handoff.py" \
    --root "$root/handoff-r$replicate" --challenges "$code/challenges.json" \
    --output "$root/handoff-r$replicate/independent_protocol_audit.json"
done
date -Is > "$root/HANDOFF_PROTOCOL_AUDITS_COMPLETE"
