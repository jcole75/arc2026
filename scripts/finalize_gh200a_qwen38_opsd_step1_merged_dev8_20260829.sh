#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
host=ubuntu@192.222.50.245
remote=/home/ubuntu/arc2026/eval_out/qwen38_bf16_opsd_step1_merged_dev8_gh200a_20260829
archive=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_step1_merged_dev8_gh200a_20260829
source_archive=/media/jcole75/8T/arc2026-runs/qwen38_bf16_opsd_dev8_u1_3_10_gh200a_20260829/run
dashboard=/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-qwen38-opsd-step1-merged-dev8-20260829
dashboard_unit=arc-dashboard-gh200a-qwen38-opsd-step1-merged-dev8-priority-20260829.service

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$archive" ]]
say "waiting for merged OPSD dev8 terminal audit"
while ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -e '$remote/AUDIT_COMPLETE' -a -s '$remote/result/run.json'"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$remote/FAILED'"; then
    mkdir "$archive"
    rsync -a --protect-args "$host:$remote/" "$archive/run/"
    exit 1
  fi
  sleep 30
done

mkdir "$archive"
mkdir "$archive/run"
rsync -a --protect-args "$host:$remote/" "$archive/run/"
cp --reflink=auto "$dashboard.json" "$dashboard.html" \
  scripts/eval_qwen38_opsd_merged_adapter_dev8.py \
  scripts/audit_qwen38_opsd_merged_dev8.py \
  scripts/queue_gh200a_qwen38_opsd_step1_merged_dev8_after_stepcap40_20260829.sh \
  "$archive/"

.venv/bin/python scripts/audit_qwen38_opsd_merged_dev8.py \
  --run "$archive/run/result/run.json" \
  --protocol "$source_archive/protocol.json" \
  --reference-evaluation "$source_archive/step_1/dev8.json" \
  --output "$archive/independent_audit.json"

systemctl --user stop "$dashboard_unit" || true
find "$archive" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$archive/SHA256SUMS"
(cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
touch "$archive/AUDIT_COMPLETE"
say "immutable merged OPSD archive complete: $archive"
