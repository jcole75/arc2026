#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_quality_speed_frontier_20260901
stage=$(mktemp -d /media/jcole75/8T/arc2026-runs/.qwen38-quality-speed-frontier.XXXXXX)
trap 'test -d "$stage" && rm -r "$stage"' EXIT

[[ ! -e "$archive" ]]
install -d "$stage/results" "$stage/provenance"
install -m 0444 \
  "$repo/eval_out/qwen38_opencode_quality_speed_frontier_20260901/result.json" \
  "$stage/results/result.json"
install -m 0444 \
  "$repo/scripts/analyze_qwen38_opencode_quality_speed_frontier.py" \
  "$repo/docs/experiments/kaggle_next_submission_decision_20260901.md" \
  "$0" \
  "$stage/provenance/"
date -Is >"$stage/ARCHIVED_AT"
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -printf '%P\0' | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
chmod -R a-w "$stage"
mv "$stage" "$archive"
trap - EXIT
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$archive/SHA256SUMS"
