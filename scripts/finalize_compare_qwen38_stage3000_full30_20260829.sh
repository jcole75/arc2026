#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runs=/media/jcole75/8T/arc2026-runs
output=$runs/qwen38-codeonly-phase2-stage3000-full30-selection-20260829
comparator=$repo/scripts/compare_opencode_full30_pairs.py
plan=$repo/docs/experiments/qwen38_codeonly_phase2_holdout15b_30k32k_plan_20260829.json

a32_first=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage3000_holdout15_c8_gh200a_20260829
a32_second=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage3000_holdout15b_c8_gh200a_20260829
b30_first=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_stage3000_holdout15_c8_gh200b_20260829
b30_second=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_stage3000_holdout15b_c8_gh200b_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$output" ]]
for archive in "$a32_first" "$a32_second" "$b30_first" "$b30_second"; do
  say "waiting for immutable full30 panel audit: $archive"
  while [[ ! -e "$archive/AUDIT_COMPLETE" || ! -s "$archive/independent_score.json" || ! -s "$archive/SHA256SUMS" ]]; do
    sleep 30
  done
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
done

mkdir "$output"
.venv/bin/python "$comparator" \
  --config A32-stage3000-full30 gh200a 32768 3000 \
    "$a32_first/independent_score.json" "$a32_second/independent_score.json" \
    matched-disjoint-panels \
  --config B30-stage3000-full30 gh200b 30000 3000 \
    "$b30_first/independent_score.json" "$b30_second/independent_score.json" \
    matched-disjoint-panels \
  --output "$output/comparison.json" \
  --markdown "$output/COMPARISON.md"
cp --reflink=auto "$comparator" "$plan" "$output/"
find "$output" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c SHA256SUMS >/dev/null)
touch "$output/AUDIT_COMPLETE"
say "terminal full30 stage3000 comparison written to $output"
