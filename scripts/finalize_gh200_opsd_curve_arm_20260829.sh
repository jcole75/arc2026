#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 HOST_LABEL SEED REMOTE_ROOT ARCHIVE_ROOT DASHBOARD_STEM" >&2
  exit 2
}
[[ $# -eq 5 ]] || usage
host_label=$1
seed=$2
remote_root=$3
archive=$4
dashboard_stem=$5
[[ "$host_label" =~ ^gh200[ab]$ ]] || usage
[[ "$seed" == 20260829 || "$seed" == 20260830 ]] || usage
if [[ "$host_label" == gh200a ]]; then
  host=ubuntu@192.222.50.245
else
  host=ubuntu@192.222.56.189
fi
repo=/home/jcole75/arc2026
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/$dashboard_stem
plan=$repo/docs/experiments/qwen38_opsd_learning_curve_dev8_plan_20260829.json

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
cd "$repo"
if [[ -e "$archive/AUDIT_COMPLETE" ]]; then
  (cd "$archive" && sha256sum -c --quiet SHA256SUMS)
  say "verified existing immutable OPSD curve archive: $archive"
  exit 0
fi
if [[ -e "$archive" ]]; then
  say "refusing to overwrite incomplete archive: $archive" >&2
  exit 12
fi

say "waiting for OPSD curve seed=$seed to finish"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -s '$remote_root/run.json' -a -e '$remote_root/AUDIT_COMPLETE' -a -s '$remote_root/QUEUE_COMPLETE'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/QUEUE_FAILED'"; then
    say "remote OPSD curve arm failed before audit" >&2
    exit 13
  fi
  sleep 30
done

mkdir -p "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
if [[ -s "$dashboard.json" ]]; then cp --reflink=auto "$dashboard.json" "$archive/"; fi
if [[ -s "$dashboard.html" ]]; then cp --reflink=auto "$dashboard.html" "$archive/"; fi
cp --reflink=auto "$plan" \
  scripts/audit_qwen38_opsd_dev8.py \
  scripts/train_qwen35_arc_opsd_lora.py \
  scripts/queue_gh200_opsd_curve_arm_20260829.sh \
  scripts/finalize_gh200_opsd_curve_arm_20260829.sh \
  "$archive/"

.venv/bin/python scripts/audit_qwen38_opsd_dev8.py \
  --run "$archive/run/run.json" \
  --protocol "$archive/run/protocol.json" \
  --output "$archive/independent_audit.json"
python3 - "$archive/independent_audit.json" "$archive/run/run.json" "$seed" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1], encoding="utf-8"))
run = json.load(open(sys.argv[2], encoding="utf-8"))
seed = int(sys.argv[3])
if audit.get("status") != "passed":
    raise SystemExit("independent OPSD curve audit did not pass")
if len(run.get("trace", [])) != 50:
    raise SystemExit("OPSD curve did not complete 50 cumulative updates")
if set(audit.get("evaluations", {})) != {"0", "5", "15", "50"}:
    raise SystemExit("OPSD curve audit checkpoints mismatch")
print(f"OPSD curve seed={seed} archive audit passed")
PY
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
touch "$archive/AUDIT_COMPLETE"
say "immutable OPSD curve archive complete: $archive"
