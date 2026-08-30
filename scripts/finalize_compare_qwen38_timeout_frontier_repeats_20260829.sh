#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
runs=/media/jcole75/8T/arc2026-runs
output=$runs/qwen38-codeonly-phase2-timeout-frontier-repeat-selection-20260829
comparator=$repo/scripts/compare_opencode_timeout_frontier_runs.py
plan=$repo/docs/experiments/qwen38_codeonly_timeout_frontier_holdout15_plan_20260829.json

a32_full=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_holdout15_c8_gh200a_20260829
b30_full=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_holdout15_c8_gh200b_20260829
a32_3000=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage3000_holdout15_c8_gh200a_20260829
b30_3000=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_stage3000_holdout15_c8_gh200b_20260829
a32_1800=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code32k_stage1800_holdout15_c8_gh200a_20260829
b30_2100=$runs/qwen38_27b_nvfp4_codeonly_phase2_bounded8k_code30k_stage2100_holdout15_c8_gh200b_20260829

say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }

cd "$repo"
[[ ! -e "$output" ]]
for archive in \
  "$a32_full" "$b30_full" "$a32_3000" "$b30_3000" "$a32_1800" "$b30_2100"; do
  say "waiting for immutable timeout-frontier audit: $archive"
  while { [[ ! -e "$archive/AUDIT_COMPLETE" && ! -e "$archive/AUDIT_COMPLETE_WITH_EXCEPTIONS" ]] \
    || [[ ! -s "$archive/independent_score.json" ]] \
    || [[ ! -s "$archive/SHA256SUMS" ]]; }; do
    sleep 30
  done
  (cd "$archive" && sha256sum -c SHA256SUMS >/dev/null)
done

mkdir "$output"
.venv/bin/python "$comparator" \
  --run A32-full3600 gh200a 32768 3600 "$a32_full/independent_score.json" \
  --run B30-full3600 gh200b 30000 3600 "$b30_full/independent_score.json" \
  --run A32-stage3000 gh200a 32768 3000 "$a32_3000/independent_score.json" \
  --run B30-stage3000 gh200b 30000 3000 "$b30_3000/independent_score.json" \
  --run A32-stage1800 gh200a 32768 1800 "$a32_1800/independent_score.json" \
  --run B30-stage2100 gh200b 30000 2100 "$b30_2100/independent_score.json" \
  --output "$output/comparison.json" \
  --markdown "$output/COMPARISON.md"
cp --reflink=auto "$comparator" "$plan" "$output/"
find "$output" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c SHA256SUMS >/dev/null)
touch "$output/AUDIT_COMPLETE"
say "terminal timeout-frontier repeat comparison written to $output"
