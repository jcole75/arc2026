#!/usr/bin/env bash
set -euo pipefail

STAGE=/home/ubuntu/arc2026-staged/qwen38_opencode_two_pair_reveal_dev4_recovery1_20260901
UNIT=arc-gh200b-qwen38-opencode-two-pair-reveal-dev4-recovery1-20260901.service
FAILED_ROOT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_two_pair_reveal_dev4_gh200b_20260901
REVEAL_ROOT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_two_pair_reveal_dev4_recovery1_gh200b_20260901
OUTPUT=/home/ubuntu/arc2026/eval_out/qwen38_opencode_two_pair_reveal_dev4_combined_audit_gh200b_20260901
CHALLENGES=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
SOLUTIONS=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
FINALIZER="$STAGE/scripts/finalize_qwen38_opencode_two_pair_reveal_dev4_recovery1.py"

for _ in $(seq 1 120); do
  state=$(systemctl is-active "$UNIT" 2>/dev/null || true)
  if [[ "$state" != active && "$state" != activating ]]; then
    break
  fi
  sleep 15
done
state=$(systemctl is-active "$UNIT" 2>/dev/null || true)
test "$state" = inactive
test -f "$REVEAL_ROOT/COMPLETE"
test ! -e "$REVEAL_ROOT/FAILED"
test -d "$FAILED_ROOT/control"
test ! -e "$OUTPUT"
test "$(sha256sum "$FINALIZER" | awk '{print $1}')" = 0176dac826ba630863b60b71f48b7aa84e4ef2d72b52b82361a6208b1559a284

cd "$STAGE"
exec /usr/bin/python3 scripts/finalize_qwen38_opencode_two_pair_reveal_dev4_recovery1.py \
  --failed-root "$FAILED_ROOT" \
  --reveal-root "$REVEAL_ROOT" \
  --challenges "$CHALLENGES" \
  --solutions "$SOLUTIONS" \
  --output-dir "$OUTPUT" \
  --bwrap-bin /usr/bin/bwrap
