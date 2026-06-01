#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN_STAMP="${1:-20260530_101917}"
TRAIN_SESSION="${2:-codet5_large_arc2_grokking_${RUN_STAMP}}"
OUT="${3:-logs/codet5_large_arc2_grokking_combined_summary_${RUN_STAMP}.md}"
TARGET_COMBOS="${4:-3}"
POLL_SECONDS="${CODET5_GROKKING_WATCH_POLL_SECONDS:-120}"

source .venv/bin/activate

echo "[watch] waiting for large CodeT5 ARC2 grokking report updates for ${RUN_STAMP}"
echo "[watch] summary output: ${OUT}"
echo "[watch] target combos: ${TARGET_COMBOS}"

last_signature=""
while true; do
  latest="$(
    find test_reports -maxdepth 1 -type f \
      -name "*codet5_large_arc2_eval_grokking_${RUN_STAMP}*.json" \
      -printf "%T@ %p\n" 2>/dev/null \
      | sort -nr \
      | awk 'NR==1{print $2}'
  )"

  if [[ -n "${latest}" ]]; then
    signature="$(
      python - "${latest}" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    data = json.load(f)
combos = data.get("combinations") or []
statuses = ",".join(str(combo.get("status", "")) for combo in combos if isinstance(combo, dict))
print(f"{len(combos)}:{statuses}")
PY
    )"

    completed_count="${signature%%:*}"
    if [[ "${signature}" != "${last_signature}" ]]; then
      last_signature="${signature}"
      {
        echo "# CodeT5 ARC2 Grokking Combined Summary"
        echo
        echo "Generated: $(date '+%F %T %Z')"
        echo
        echo "Large report: ${latest}"
        echo
        echo "Completed/recorded large combos: ${completed_count}/${TARGET_COMBOS}"
        echo
        python scripts/summarize_codet5_grokking_results.py \
          test_reports/*codet5_*arc2_eval_grokking*.json
      } | tee "${OUT}"
      python scripts/update_codet5_grokking_writeup.py
    fi

    if [[ "${completed_count}" -ge "${TARGET_COMBOS}" ]]; then
      echo "[watch] target combo count reached: ${completed_count}/${TARGET_COMBOS}"
      break
    fi
  fi

  if ! tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; then
    {
      echo "# CodeT5 ARC2 Grokking Combined Summary"
      echo
      echo "Generated: $(date '+%F %T %Z')"
      echo
      if [[ -n "${latest}" ]]; then
        echo "Large report: ${latest}"
        echo
        echo "Training session ended with ${completed_count:-0}/${TARGET_COMBOS} recorded large combos."
        echo
        python scripts/summarize_codet5_grokking_results.py \
          test_reports/*codet5_*arc2_eval_grokking*.json
      else
        echo "Training session ended before a matching report appeared."
      fi
      echo
    } | tee "${OUT}"
    python scripts/update_codet5_grokking_writeup.py
    break
  fi
  sleep "${POLL_SECONDS}"
done
