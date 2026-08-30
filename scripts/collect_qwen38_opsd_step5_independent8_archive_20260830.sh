#!/usr/bin/env bash
set -Eeuo pipefail

# Controller-side post-terminal collector. The remote A finalizer never writes
# to /media; this script runs on the controller after the remote immutable
# archive is complete and verifies the copied SHA256SUMS before publishing the
# local mirror.
host=ubuntu@192.222.50.245
remote_archive=/home/ubuntu/arc2026/eval_out/qwen38_opsd_step5_independent8_ab_archive_gh200a_20260830
local_archive=/media/jcole75/8T/arc2026-runs/qwen38_opsd_step5_independent8_ab_gh200a_20260830
say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

if [[ -e "$local_archive" ]]; then
  if [[ -e "$local_archive/AUDIT_COMPLETE" && -s "$local_archive/SHA256SUMS" && -e "${local_archive}.LOCAL_COLLECTION_COMPLETE" ]]; then
    (cd "$local_archive" && sha256sum -c --quiet SHA256SUMS)
    say "verified existing local immutable mirror: $local_archive"
    exit 0
  fi
  say "refusing to overwrite incomplete local mirror: $local_archive" >&2
  exit 12
fi

ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
  "test -e '$remote_archive/AUDIT_COMPLETE' -a -s '$remote_archive/SHA256SUMS'"
mkdir -p "$(dirname "$local_archive")"
rsync -a --checksum --protect-args "$host:$remote_archive/" "$local_archive/"
(cd "$local_archive" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$local_archive"
printf 'source_host=%s\nsource_archive=%s\ncollected_at=%s\n' \
  "$host" "$remote_archive" "$(date -Is)" >"${local_archive}.LOCAL_COLLECTION_COMPLETE"
say "verified local immutable mirror: $local_archive"
