#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote_root=/home/ubuntu/arc2026/eval_out/qwen38_bf16_opsd_dev8_u1_3_10_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_dev8_u1_3_10_gh200a_20260829
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-opsd-dev8-u1-3-10-20260829
dashboard_unit=arc-dashboard-gh200a-qwen38-opsd-dev8-20260829.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$archive" ]]
say "waiting for terminal audited OPSD dev8"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -e '$remote_root/AUDIT_COMPLETE' -a -s '$remote_root/run.json' -a -s '$remote_root/protocol.json'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote_root/FAILED'"; then
    say "remote OPSD run failed; preserving artifacts for diagnosis" >&2
    mkdir "$archive"
    rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
    find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
    exit 1
  fi
  sleep 30
done

mkdir "$archive"
mkdir "$archive/run"
rsync -a --protect-args "$host:$remote_root/" "$archive/run/"
cp --reflink=auto "$dashboard.json" "$dashboard.html" \
  scripts/audit_qwen38_opsd_dev8.py \
  scripts/train_qwen35_arc_opsd_lora.py \
  scripts/queue_gh200a_qwen38_opsd_dev8_after_coverage_pre28k_20260829.sh \
  "$archive/"

.venv/bin/python scripts/audit_qwen38_opsd_dev8.py \
  --run "$archive/run/run.json" \
  --protocol "$archive/run/protocol.json" \
  --output "$archive/independent_audit.json"

systemctl --user stop "$dashboard_unit" || true
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
say "immutable OPSD dev8 archive complete: $archive"
