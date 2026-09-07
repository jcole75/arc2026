#!/usr/bin/env bash
set -Eeuo pipefail
staged=/home/ubuntu/arc2026-staged
runs=/lambda/nfs/east-3/arc2026-drm/runs
gate=$runs/opencode_pro_development_after_repair_20260904
root=$runs/opencode_pro_student_alone_20260904
code=$staged/opencode-student-training-20260904
bundle=$staged/opencode-pro-compact-development-20260904
runtime=$staged/opencode-pro-collection16-retry1-20260904
unit=arc-opencode-pro-development-after-repair-20260904.service
for _ in $(seq 1 1800); do
  state=$(systemctl show "$unit" -p ActiveState --value)
  [[ "$state" != failed ]]
  if [[ -f "$gate/27B_GATE_COMPLETE.json" ]]; then break; fi
  sleep 60
done
[[ "$(systemctl show "$unit" -p ActiveState --value)" == inactive ]]
[[ "$(systemctl show "$unit" -p Result --value)" == success ]]
[[ -f "$gate/ALL_ARMS_FROZEN" ]]
python3 - "$gate/27B_GATE_COMPLETE.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='27B_DEVELOPMENT_GATE_COMPLETE'
assert set(r['artifact_sha256'])=={'scores.json','protocol_audit.json','selection.json'}
assert r['promoted'] is False
PY
mountpoint -q /lambda/nfs/east-3
[[ ! -e "$root" ]]
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
(cd "$code" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
cp "$gate/27B_GATE_COMPLETE.json" "$root/PRIOR_GATE.json"
export PYTHONPATH=$code:$staged/qwen38-write-tool-awbc-v2-20260902/runtime-overlay
python=/lambda/nfs/east-3/arc2026-drm/qwen35_27b_train/venv/bin/python
model=/lambda/nfs/east-3/arc2026-drm/models/Qwen3.5-4B-851bf6e8-opencode-student-20260904
timeout --signal=TERM --kill-after=60 7260 "$python" -u "$code/train_opencode_compact_lora.py" \
  --corpus "$runs/opencode_pro_student_corpus_20260904" --tokens "$runs/opencode_pro_student_tokens_20260904" \
  --plan "$code/opencode_pro_4b_student_gate_20260904.json" --model "$model" --tokenizer "$model" \
  --output "$root/training" > "$root/training.log" 2>&1
[[ -f "$root/training/COMPLETE.json" ]]
unset PYTHONPATH
for replicate in 0 1; do
  /bin/bash "$staged/run_opencode_student_bf16_arm_20260904.sh" "$bundle" "$runtime" "$root/base-r$replicate" "$replicate"
  for update in 7 14; do
    /bin/bash "$staged/run_opencode_student_bf16_arm_20260904.sh" "$bundle" "$runtime" "$root/adapter-u$update-r$replicate" "$replicate" "$root/training/checkpoint-$update/adapter"
  done
done
# Handoff and escalation remain separate prerequisite comparisons before promotion.
date -Is > "$root/STUDENT_ALONE_ARMS_FROZEN"
