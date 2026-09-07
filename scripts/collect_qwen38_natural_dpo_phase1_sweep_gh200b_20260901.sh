#!/usr/bin/env bash
set -euo pipefail

host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_natural_dpo_phase1_sweep_gh200b_20260901
archive=/media/jcole75/8T/arc2026-runs/qwen38_natural_dpo_phase1_sweep_gh200b_20260901
staging=${archive}.staging
receipt=${archive}.LOCAL_COLLECTION_COMPLETE

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
verify_local_remote_manifest() {
  local local_root=$1 remote_root=$2 digest path relative actual
  while read -r digest path; do
    path=${path#\*}
    relative=${path#"$remote_root"/}
    [[ "$relative" != "$path" && -f "$local_root/$relative" ]]
    actual=$(sha256sum "$local_root/$relative" | awk '{print $1}')
    [[ "$actual" == "$digest" ]]
  done <"$local_root/SHA256SUMS"
}
if [[ -s "$receipt" ]]; then
  exit 0
fi
[[ ! -e "$archive" && ! -e "$staging" ]]
while true; do
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/SWEEP_COMPLETE'"; then
    break
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s '$remote/FAILED'"; then
    say 'remote sweep failed; leaving artifacts in place for diagnosis'
    exit 1
  fi
  sleep 30
done
say 'verifying immutable remote sweep manifest'
ssh -o BatchMode=yes "$host" "cd '$remote' && sha256sum -c --quiet SHA256SUMS"
mkdir -p "$staging"
rsync -a --numeric-ids "$host:$remote/" "$staging/"
verify_local_remote_manifest "$staging" "$remote"
chmod -R a-w "$staging"
mv "$staging" "$archive"
verify_local_remote_manifest "$archive" "$remote"
printf 'utc=%s\nremote=%s\narchive=%s\nmanifest_sha256=%s\n' \
  "$(date -u +%FT%TZ)" "$remote" "$archive" "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')" >"$receipt"
chmod a-w "$receipt"
say 'local immutable sweep archive collected and verified'
