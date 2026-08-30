#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp4-32k-c8-strict15-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-32k-c8-holdout15-kaggle.ipynb
expected_source_sha=3a492d10c6cf4693d98a3efb0de57a01f5ccf7e075c7f13c342cafa8dc7366d0
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-32k-c8-strict15-kaggle-20260829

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
  if ! .venv/bin/python scripts/independent_rescore_opencode_records.py "${rescore_args[@]}"; then
    printf '%s\n' 'Independent scoring was not possible; inspect the archived records and manifest.' \
      >"$output_root/INDEPENDENT_SCORE_ERROR.txt"
  fi
fi

find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)
echo "[$(date -Is)] archived terminal Kaggle output at $output_root"
