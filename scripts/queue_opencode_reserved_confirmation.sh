#!/usr/bin/env bash
set -Eeuo pipefail
staged=/home/ubuntu/arc2026-staged
runs=/lambda/nfs/east-3/arc2026-drm/runs
decision=$staged/opencode_pro_confirmation_candidate_20260904.json
root=$runs/opencode_pro_reserved_confirmation_20260904
code=$staged/opencode-confirmation-coordinator-20260904
bundle=$staged/opencode_pro_confirmation_runtime_20260904
runtime=$staged/opencode-pro-collection16-retry1-20260904
unit=arc-opencode-pro-reserved-confirmation-20260904.service
for _ in $(seq 1 3600); do
  if [[ -f "$decision" ]]; then break; fi
  sleep 60
done
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$decision")
[[ ! -e "$root" ]]
mkdir "$root"
cp "$decision" "$root/DECISION.json"
if [[ "$status" == NO_DEVELOPMENT_CANDIDATE_QUALIFIED ]]; then date -Is > "$root/SKIPPED_NO_QUALIFYING_POLICY"; exit 0; fi
[[ "$status" == CANDIDATE_CHOSEN_REQUIRES_POLICY_FREEZE ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
(cd "$code" && sha256sum -c --quiet SHA256SUMS)
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
"$python" "$code/freeze_opencode_confirmation_policy.py" --decision "$decision" --bundle "$bundle" \
  --runtime "$runtime" --output "$root/POLICY.json"
"$python" -u "$code/run_opencode_reserved_confirmation.py" --policy "$root/POLICY.json" --bundle "$bundle" \
  --runtime "$runtime" --output "$root/arms" --unit "$unit"
date -Is > "$root/CONFIRMATION_GENERATION_COMPLETE"
