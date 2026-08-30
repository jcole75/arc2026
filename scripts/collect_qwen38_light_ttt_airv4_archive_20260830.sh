#!/usr/bin/env bash
set -Eeuo pipefail

host=${QWEN38_TTT_COLLECT_HOST:-ubuntu@192.222.56.189}
remote=${QWEN38_TTT_COLLECT_REMOTE:-/home/ubuntu/arc2026/eval_out/qwen38_light_ttt_airv4_bf16_first4_archive_gh200b_20260830}
destination_parent=${QWEN38_TTT_COLLECT_PARENT:-/media/jcole75/8T/arc2026-runs}
local=${QWEN38_TTT_COLLECT_LOCAL:-$destination_parent/qwen38_light_ttt_airv4_bf16_first4_gh200b_20260830}
receipt=$local.LOCAL_COLLECTION_COMPLETE

if [[ -e "$receipt" ]]; then
  (cd "$local" && sha256sum -c --quiet SHA256SUMS)
  printf 'verified_existing=%s\n' "$local"
  exit 0
fi
[[ ! -e "$local" ]]
ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -e '$remote/AUDIT_COMPLETE' && cd '$remote' && sha256sum -c --quiet SHA256SUMS"

partial=$(mktemp -d "$destination_parent/.qwen38-light-ttt-airv4.partial.XXXXXX")
cleanup() {
  if [[ -n "${partial:-}" && -d "$partial" ]]; then
    rm -rf -- "$partial"
  fi
}
trap cleanup EXIT
rsync -a --checksum --protect-args "$host:$remote/" "$partial/"

# The v1 remote finalizer emitted absolute archive paths. Preserve that
# original manifest, then make a portable equivalent for the local mirror.
cp --reflink=auto "$partial/SHA256SUMS" "$partial/SHA256SUMS.remote"
sed "s#  $remote/#  ./#" "$partial/SHA256SUMS.remote" >"$partial/SHA256SUMS"
(cd "$partial" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$partial"
mv "$partial" "$local"
partial=
trap - EXIT
printf 'collected_at=%s\nremote=%s:%s\nremote_manifest_preserved=SHA256SUMS.remote\n' \
  "$(date -Is)" "$host" "$remote" >"$receipt"
printf 'immutable_local_archive=%s\n' "$local"
