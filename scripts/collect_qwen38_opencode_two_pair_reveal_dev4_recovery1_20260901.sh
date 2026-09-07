#!/usr/bin/env bash
set -euo pipefail

HOST=ubuntu@192.222.56.189
FINALIZER=arc-gh200b-qwen38-opencode-two-pair-reveal-dev4-finalizer-20260901.service
REMOTE_BASE=/home/ubuntu/arc2026/eval_out
FAILED=qwen38_opencode_two_pair_reveal_dev4_gh200b_20260901
REVEAL=qwen38_opencode_two_pair_reveal_dev4_recovery1_gh200b_20260901
COMBINED=qwen38_opencode_two_pair_reveal_dev4_combined_audit_gh200b_20260901
DEST=/media/jcole75/8T/arc2026-runs/qwen38_opencode_two_pair_reveal_dev4_recovered_gh200b_20260901
STAGE="${DEST}.partial"

for _ in $(seq 1 120); do
  state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" \
    "systemctl is-active '$FINALIZER' 2>/dev/null || true")
  if [[ "$state" != active && "$state" != activating ]]; then
    break
  fi
  sleep 15
done
state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" \
  "systemctl is-active '$FINALIZER' 2>/dev/null || true")
test "$state" = inactive
ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" \
  "test -f '$REMOTE_BASE/$COMBINED/AUDIT_COMPLETE' && cd '$REMOTE_BASE/$COMBINED' && sha256sum -c --quiet SHA256SUMS"
test ! -e "$DEST"
mkdir -p "$STAGE"
rsync -a --partial "$HOST:$REMOTE_BASE/$FAILED/" "$STAGE/original_failed_control/"
rsync -a --partial "$HOST:$REMOTE_BASE/$REVEAL/" "$STAGE/reveal_recovery/"
rsync -a --partial "$HOST:$REMOTE_BASE/$COMBINED/" "$STAGE/combined_audit/"
cp /home/jcole75/arc2026/docs/experiments/qwen38_opencode_two_pair_reveal_dev4_plan_20260901.json "$STAGE/"
cp /home/jcole75/arc2026/docs/experiments/qwen38_opencode_two_pair_reveal_dev4_recovery1_plan_20260901.json "$STAGE/"
cp /home/jcole75/arc2026/scripts/finalize_qwen38_opencode_two_pair_reveal_dev4_recovery1.py "$STAGE/"
(
  cd "$STAGE"
  find . -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
mv "$STAGE" "$DEST"
find "$DEST" -type f -exec chmod 0444 {} +
find "$DEST" -type d -exec chmod 0555 {} +
printf '%s\n' "$DEST"
