#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 CAP REMOTE_ROOT ARCHIVE_ROOT" >&2
  exit 2
}
[[ $# -eq 3 ]] || usage
cap=$1
remote_root=$2
archive=$3
[[ "$cap" == 128 || "$cap" == 256 ]] || usage

repo=/home/jcole75/arc2026
host=ubuntu@192.222.56.189
remote_repo=/home/ubuntu/arc2026
plan=$repo/docs/experiments/qwen38_opsd_rollout_cap_sweep_b_20260830.json
auditor=$repo/scripts/audit_qwen38_opsd_dev8.py
cap_runner=$repo/scripts/run_gh200b_opsd_rollout_cap_arm_20260830.sh
expected_plan_sha=c2e62226020ea44a94d1504550779a7f5c18cea6f04adbfb74503a8f1b0e998b
expected_auditor_sha=989e0168195ffd7d7b130a8e2650f10fb4412a7c6b1b6bdb1896d508760ccf48
expected_dev='ff72ca3e,12422b43,31adaf00,88207623,dae9d2b5,3428a4f5,9110e3c5,1cf80156'
expected_remote_root=$remote_repo/eval_out/qwen38_bf16_opsd_rollout_cap${cap}_seed20260830_dev8_1_3_5_gh200b_20260830
expected_archive=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_rollout_cap${cap}_seed20260830_dev8_1_3_5_gh200b_20260830

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

[[ "$remote_root" == "$expected_remote_root" ]]
[[ "$archive" == "$expected_archive" ]]
[[ -s "$plan" && "$(sha256sum "$plan" | awk '{print $1}')" == "$expected_plan_sha" ]]
[[ -s "$auditor" && "$(sha256sum "$auditor" | awk '{print $1}')" == "$expected_auditor_sha" && -s "$cap_runner" ]]
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable cap${cap} archive: $archive"
  exit 0
fi
[[ ! -e "$archive" ]] || { say "refusing to overwrite incomplete archive: $archive" >&2; exit 12; }

say "waiting for audited remote cap${cap} root"
while :; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote_root/FAILED'"; then
    say "remote cap${cap} arm failed; preserving remote artifacts" >&2
    exit 13
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
    "test -e '$remote_root/AUDIT_COMPLETE' -a -e '$remote_root/QUEUE_COMPLETE' -a -s '$remote_root/run.json'"; then
    break
  fi
  sleep 30
done

mkdir -p "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
cp --reflink=auto "$plan" "$auditor" "$cap_runner" "$archive/"

"$repo/.venv/bin/python" "$auditor" \
  --run "$archive/run/run.json" \
  --protocol "$archive/run/protocol.json" \
  --output "$archive/independent_audit.json"
python3 - "$archive/independent_audit.json" "$archive/run/run.json" "$archive/run/protocol.json" "$cap" "$expected_dev" <<'PY'
import json
import sys
from pathlib import Path

audit = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
run = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
protocol = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
cap = int(sys.argv[4])
expected_dev = sys.argv[5].split(",")
if audit.get("status") != "passed" or audit.get("dev_query_count") != 11:
    raise SystemExit("independent cap audit failed")
if sorted(int(value) for value in audit.get("evaluations", {}) if value != "0") != [1, 3, 5]:
    raise SystemExit("independent cap audit checkpoints mismatch")
if run.get("status") != "complete" or run.get("dev_task_ids") != expected_dev:
    raise SystemExit("run panel mismatch")
if run.get("query_labels_used_for_training") is not False:
    raise SystemExit("run is not label-safe")
args = protocol.get("args") or {}
if int(args.get("rollout_max_new_tokens", -1)) != cap:
    raise SystemExit("archived rollout cap mismatch")
if [int(value) for value in protocol.get("checkpoints", [])] != [1, 3, 5]:
    raise SystemExit("archived checkpoint mismatch")
for step, value in run.get("evaluations", {}).items():
    if int(value.get("tasks", 0)) != 8 or int(value.get("rows", 0)) != 11:
        raise SystemExit(f"archived panel mismatch at step {step}")
summary = {
    "cap": cap,
    "training_seed": 20260830,
    "split_seed": 20260829,
    "dev_task_count": 8,
    "dev_query_count": 11,
    "trace_updates": len(run.get("trace", [])),
    "evaluations": {
        step: {
            key: value.get(key)
            for key in ("exact_tasks", "exact_rows", "generated_tokens", "elapsed_seconds", "capped_rows")
        }
        for step, value in run.get("evaluations", {}).items()
    },
}
Path(Path(sys.argv[1]).parent / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
PY

find "$archive" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE \
  -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
touch "$archive/AUDIT_COMPLETE"
say "immutable cap${cap} archive complete: $archive"
