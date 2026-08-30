#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
kernel=jcole75/qwen38-fp8-tp2x2-65k-c4-easy4-16k-20260829
output=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp2x2-65k-c4-easy4-16k-kaggle-20260829
solutions=$repo/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json

cd "$repo"
[[ ! -e "$output" ]]
while :; do
  status=$(.venv/bin/kaggle kernels status "$kernel")
  printf '[%s] 16K easy4 gate: %s\n' "$(date -Is)" "$status"
  case "$status" in *COMPLETE*|*ERROR*|*CANCEL_ACKNOWLEDGED*|*CANCELLED*) break;; esac
  sleep 30
done
mkdir "$output"
printf '%s\n' "$status" >"$output/KAGGLE_STATUS.txt"
.venv/bin/kaggle kernels output "$kernel" -p "$output" --force
if [[ -s "$output/opencode_fallback_records.json" ]]; then
  record_count=$(python3 - "$output/opencode_fallback_records.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1])); rows=d if isinstance(d,list) else d.get("records",d.get("results",[]))
print(len(rows) if isinstance(rows,list) else 0)
PY
  )
else
  record_count=0
fi
if (( record_count > 0 )); then
  args=(--records "$output/opencode_fallback_records.json" --solutions "$solutions" --output "$output/independent_score.json")
  [[ ! -s "$output/opencode_orchestrator_state.json" ]] || args+=(--orchestrator-state "$output/opencode_orchestrator_state.json")
  .venv/bin/python scripts/independent_rescore_opencode_records.py "${args[@]}"
else
  printf '{"classification":"timing_or_execution_failure","record_count":0}\n' >"$output/zero_record_audit.json"
fi
find "$output" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >"$output/SHA256SUMS"
(cd "$output" && sha256sum -c SHA256SUMS >/dev/null)
printf '[%s] immutable 16K easy4 gate archived at %s\n' "$(date -Is)" "$output"
