#!/usr/bin/env bash
set -Eeuo pipefail

remote=ubuntu@192.222.50.245
source_path=/home/ubuntu/arc2026/eval_out/qwen38_double_luna_confirm15_archive_gh200a_20260830
destination_parent=/media/jcole75/8T/arc2026-runs
destination=$destination_parent/qwen38_double_luna_confirm15_archive_gh200a_20260830

[[ -d "$destination_parent" ]]
[[ ! -e "$destination" ]]
ssh -o BatchMode=yes "$remote" \
  "test -f '$source_path/AUDIT_COMPLETE' && test -s '$source_path/SHA256SUMS' && cd '$source_path' && sha256sum -c --quiet SHA256SUMS"

partial=$(mktemp -d "$destination_parent/.qwen38-double-luna-confirm15.partial.XXXXXX")
cleanup() {
  if [[ -n "${partial:-}" && -d "$partial" ]]; then
    rm -rf -- "$partial"
  fi
}
trap cleanup EXIT

rsync -a --checksum "$remote:$source_path/" "$partial/"
(cd "$partial" && sha256sum -c --quiet SHA256SUMS)
[[ -f "$partial/AUDIT_COMPLETE" ]]
python3 - "$partial/result/qwen38_double_luna_confirm15_20260830.comparison.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
payload = json.loads(path.read_text())
if payload.get("status") != "audited":
    raise SystemExit("comparison is not audited")
goal = payload.get("goal") or {}
if goal.get("luna_baseline_points") != 5.5 or goal.get("target_points") != 11.0:
    raise SystemExit("comparison goal contract mismatch")
if payload.get("attempt_1_preserved_byte_identically") is not True:
    raise SystemExit("frozen Qwen primary was not preserved")
if payload.get("protocol_clean_task_count") != 15:
    raise SystemExit("not all confirm15 tasks are protocol-clean")
if payload.get("successful_forbidden_executions") != 0:
    raise SystemExit("forbidden execution audit failed")
print(
    "audited_points="
    + str((payload.get("final_hybrid") or {}).get("official_top2_points"))
    + " target_achieved="
    + str(goal.get("achieved")).lower()
)
PY

chmod -R a-w "$partial"
mv "$partial" "$destination"
partial=
trap - EXIT
printf 'immutable_local_archive=%s\n' "$destination"
