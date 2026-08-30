#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
kernel_id=jcole75/qwen38-fp8-tp4-65k-c4-easy4-gate-20260829
source_path=notebooks/arc2026-opencode-qwen38-fp8-tp4-65k-c4-easy4-kaggle.ipynb
expected_source_sha=7aabe809a1f92ecb00ba5fe7bbd37f67e262728b425d0a67b2a719faf467fcb7
solutions=dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-easy4-kaggle-20260829

cd "$repo"
[[ "$(sha256sum "$source_path" | awk '{print $1}')" == "$expected_source_sha" ]]
[[ -s "$solutions" ]]
[[ ! -e "$output_root" ]]

while true; do
  status=$(.venv/bin/kaggle kernels status "$kernel_id")
  echo "[$(date -Is)] easy4 gate: $status"
  case "$status" in
    *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break ;;
  esac
  sleep 30
done

mkdir "$output_root"
printf '%s\n' "$status" >"$output_root/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel_id" -p "$output_root" --force

record_count=0
if [[ -s "$output_root/opencode_fallback_records.json" ]]; then
  record_count=$(
    .venv/bin/python - "$output_root/opencode_fallback_records.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
records = payload.get("records", []) if isinstance(payload, dict) else payload
print(len(records) if isinstance(records, list) else 0)
PY
  )
fi
if (( record_count > 0 )); then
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
echo "[$(date -Is)] immutable four-task FP8 TP4 gate archived at $output_root"
