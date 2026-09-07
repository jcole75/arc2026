#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen escalation bundle}
runtime=${2:?verified runtime bundle}
root=${3:?unique cascade output}
replicate=${4:?replicate}
unit=${5:?own systemd unit}
adapter=${6:-}
proposal_model=${7:-student}
[[ "$proposal_model" == student || "$proposal_model" == teacher27b ]]
observer=
cleanup() { rc=$?; trap - EXIT; if [[ -n "$observer" ]]; then kill -TERM "$observer" 2>/dev/null || true; wait "$observer" 2>/dev/null || true; fi; exit "$rc"; }
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
trap cleanup EXIT
trap 'exit 143' TERM
started=$(python3 -c 'import time; print(time.time())')
printf '%s\n' "$started" > "$root/GLOBAL_STARTED_UNIX"
python=/lambda/nfs/east-3/arc2026-drm/venv/bin/python
panel=development
if [[ -f "$bundle/EVALUATION_PANEL" ]]; then panel=$(cat "$bundle/EVALUATION_PANEL"); fi
launcher=$bundle/run_opencode_student_bf16_arm.sh
if [[ "$proposal_model" == teacher27b ]]; then launcher=$bundle/run_opencode_compact_bf16_arm.sh; fi
/bin/bash "$launcher" "$bundle" "$runtime" "$root/student" "$replicate" "$adapter" "$started" escalation_student
"$python" "$bundle/prepare_opencode_escalation.py" --student "$root/student/evaluation" \
  --challenges "$bundle/challenges.json" --split "$bundle/split_manifest.json" \
  --started-unix "$started" --panel "$panel" --output "$root/routing" > "$root/routing.log"
"$python" "$bundle/observe_opencode_escalation.py" --root "$root" --challenges "$bundle/challenges.json" \
  --started-unix "$started" > "$root/observer.log" 2>&1 &
observer=$!
count=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$root/routing/challenges.json")
if [[ "$count" -gt 0 ]]; then
  /bin/bash "$bundle/run_opencode_escalation_teacher.sh" "$root/routing" "$runtime" "$root/teacher" "$unit" "$started"
else
  date -Is > "$root/TEACHER_SKIPPED"
fi
wait "$observer"
observer=
[[ -f "$root/CASCADE_FROZEN.json" ]]
date -Is > "$root/ESCALATION_ARM_COMPLETE"
