#!/usr/bin/env bash
set -euo pipefail

HOST=ubuntu@192.222.56.189
SERVICE=arc-gh200b-qwen38-opencode-cheap-first-fallback-dev4-20260901.service
REMOTE=/home/ubuntu/arc2026/eval_out/qwen38_opencode_cheap_first_fallback_dev4_gh200b_20260901
ARCHIVE_ROOT=/media/jcole75/8T/arc2026-runs
TARGET="$ARCHIVE_ROOT/qwen38_opencode_cheap_first_fallback_dev4_gh200b_20260901"
PARTIAL="$TARGET.partial"

state=$(ssh -o BatchMode=yes "$HOST" "sudo systemctl show '$SERVICE' -p ActiveState --value")
test "$state" = inactive
ssh -o BatchMode=yes "$HOST" "test -f '$REMOTE/AUDIT_COMPLETE' && test -f '$REMOTE/SHA256SUMS' && cd '$REMOTE' && sha256sum -c --quiet SHA256SUMS && test \"\$(jq -r .status independent_audit.json)\" = PASS"
test ! -e "$TARGET"
test ! -e "$PARTIAL"
mkdir -p "$PARTIAL"
rsync -a --numeric-ids "$HOST:$REMOTE/" "$PARTIAL/"
(
  cd "$PARTIAL"
  sha256sum -c --quiet SHA256SUMS
  test "$(jq -r .status independent_audit.json)" = PASS
)
mv "$PARTIAL" "$TARGET"
chmod -R a-w "$TARGET"
printf 'collected_utc=%s\nremote=%s\nservice=%s\nmanifest_sha256=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$HOST:$REMOTE" "$SERVICE" \
  "$(sha256sum "$TARGET/SHA256SUMS" | awk '{print $1}')" \
  >"$TARGET.LOCAL_COLLECTION_COMPLETE"
chmod a-w "$TARGET.LOCAL_COLLECTION_COMPLETE"
printf '%s\n' "$TARGET"
