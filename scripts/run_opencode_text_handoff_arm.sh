#!/usr/bin/env bash
set -Eeuo pipefail
bundle=${1:?frozen handoff bundle}
runtime=${2:?verified runtime bundle}
root=${3:?unique arm root}
replicate=${4:?replicate}
[[ ! -e "$root" ]]
(cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
mkdir "$root"
started=$(python3 -c 'import time; print(time.time())')
printf '%s\n' "$started" > "$root/GLOBAL_STARTED_UNIX"
# Fresh BF16 teacher work, its startup, teardown, and student startup share this clock.
/bin/bash "$bundle/run_opencode_compact_bf16_arm.sh" "$bundle" "$runtime" "$root/teacher" "$replicate" '' "$started" teacher
/lambda/nfs/east-3/arc2026-drm/venv/bin/python "$bundle/opencode_text_handoff.py" \
  --teacher "$root/teacher/evaluation" --challenges "$bundle/challenges.json" \
  --started-unix "$started" --output "$root/handoff.json"
/bin/bash "$bundle/run_opencode_student_bf16_arm.sh" "$bundle" "$runtime" "$root/student" "$replicate" '' "$started" full "$root/handoff.json"
date -Is > "$root/HANDOFF_ARM_FROZEN"
