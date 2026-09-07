#!/usr/bin/env bash
set -Eeuo pipefail
staged=/home/ubuntu/arc2026-staged
runs=/lambda/nfs/east-3/arc2026-drm/runs
student=$runs/opencode_pro_student_alone_20260904
root=$runs/opencode_pro_selected_student_escalation_20260904
bundle=$staged/opencode_pro_escalation_bundle_20260904
unit=arc-opencode-pro-selected-escalation-20260904.service
for _ in $(seq 1 2900); do
  if [[ -f "$student/STUDENT_GATE_COMPLETE.json" ]]; then break; fi
  sleep 60
done
[[ -f "$runs/opencode_pro_student_text_handoff_20260904/HANDOFF_PROTOCOL_AUDITS_COMPLETE" ]]
[[ -f "$runs/opencode_escalation_cpu_smoke_20260904/SMOKE_PASS.json" ]]
policy=$(python3 - "$student/STUDENT_GATE_COMPLETE.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='STUDENT_DEVELOPMENT_ASSESSED' and r['promoted'] is False
policy=r['escalation_student_policy']
assert policy in ('base','adapter-7','adapter-14'),'No protocol-clean escalation selection'
print(policy)
PY
)
[[ ! -e "$root" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
mkdir "$root"
cp "$student/STUDENT_GATE_COMPLETE.json" "$root/SELECTION_RECEIPT.json"
adapter=
if [[ "$policy" != base ]]; then adapter=$student/training/checkpoint-${policy#adapter-}/adapter; fi
for replicate in 0 1; do
  /bin/bash "$bundle/run_opencode_escalation_arm.sh" "$bundle" \
    "$staged/opencode-pro-collection16-retry1-20260904" "$root/escalation-r$replicate" "$replicate" "$unit" "$adapter"
done
date -Is > "$root/ESCALATION_ARMS_FROZEN"
