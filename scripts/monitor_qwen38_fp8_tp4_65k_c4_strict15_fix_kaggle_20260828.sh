#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp4-65k-c4-strict15-fix-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-32k-c8-holdout15-kaggle.ipynb
expected_source_sha=de6a3cb25b1cc1eb45239e245803ece714e3be99bc0f11227c253b2fba666233
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-strict15-fix-v2-kaggle-20260829

cd "$repo"
[[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
[[ -s "$solutions" ]]
[[ ! -e "$output_root" ]]

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 60
done

mkdir "$output_root"
printf '%s\n' "$status" >"$output_root/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force

if [[ -s "$output_root/opencode_fallback_records.json" ]]; then
  rescore_args=(
    --records "$output_root/opencode_fallback_records.json"
    --solutions "$solutions"
    --output "$output_root/independent_score.json"
  )
  if [[ -s "$output_root/opencode_orchestrator_state.json" ]]; then
    rescore_args+=(--orchestrator-state "$output_root/opencode_orchestrator_state.json")
  fi
  .venv/bin/python scripts/independent_rescore_opencode_records.py "${rescore_args[@]}"
fi

find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] immutable corrected FP8 TP4 gate archived at $output_root"
