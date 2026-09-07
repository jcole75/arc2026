#!/usr/bin/env bash
set -euo pipefail

host=ubuntu@192.222.56.189
remote=/lambda/nfs/east-3/arc2026-drm/runs/qwen38_verified_public_dpo_lora_step8_gh200b_20260901
local=/media/jcole75/8T/arc2026-runs/qwen38_verified_public_dpo_lora_step8_gh200b_20260901
receipt=${local}.LOCAL_COLLECTION_COMPLETE

if [[ -e "$local" || -e "$receipt" ]]; then
  echo "refusing to overwrite existing archive or receipt" >&2
  exit 1
fi

staging=$(mktemp -d "$(dirname "$local")/.qwen38-dpo-step8.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
rsync -a -- "$host:$remote/" "$staging/"

while read -r expected absolute; do
  relative=${absolute#"$remote"/}
  actual=$(sha256sum "$staging/$relative" | cut -d' ' -f1)
  [[ "$actual" == "$expected" ]] || {
    echo "hash mismatch: $relative" >&2
    exit 1
  }
done <"$staging/SHA256SUMS"

mv -- "$staging" "$local"
trap - EXIT
printf 'host=%s\nremote=%s\ncollected_at=%s\nmanifest_sha256=%s\n' \
  "$host" "$remote" "$(date -Is)" "$(sha256sum "$local/SHA256SUMS" | cut -d' ' -f1)" \
  >"$receipt"
chmod -R a-w "$local" "$receipt"
echo "$local"
