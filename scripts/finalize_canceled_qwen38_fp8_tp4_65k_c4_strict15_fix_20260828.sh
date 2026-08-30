#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
monitor=arc-kaggle-qwen38-fp8-tp4-65k-c4-strict15-fix-monitor-20260828.service
output_root=/media/jcole75/8T/arc2026-runs/qwen38-fp8-tp4-65k-c4-strict15-fix-v2-kaggle-20260829

cd "$repo"

while systemctl --user is-active --quiet "$monitor"; do
  sleep 15
done

[[ -d "$output_root" ]]

OUTPUT_ROOT="$output_root" .venv/bin/python - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
records_path = root / "opencode_fallback_records.json"
record_count = 0
task_ids: set[str] = set()
if records_path.is_file():
    payload = json.loads(records_path.read_text())
    records = payload.get("records", []) if isinstance(payload, dict) else []
    if isinstance(records, list):
        record_count = len(records)
        for record in records:
            if not isinstance(record, dict):
                continue
            task_id = record.get("task_id") or record.get("id")
            if isinstance(task_id, str):
                task_ids.add(task_id)

status_path = root / "KAGGLE_STATUS.txt"
status = status_path.read_text().strip() if status_path.is_file() else "unknown"
marker = {
    "classification": "PARTIAL_NON_QUALITY",
    "eligible_for_model_quality_comparison": False,
    "eligible_for_score_extrapolation": False,
    "reason": (
        "The 15-task c=4 Kaggle arm was intentionally canceled after approximately "
        "32 wall minutes because four L4 GPUs consume four quota hours per wall hour."
    ),
    "replacement_policy": (
        "Kaggle c=4 quality gates use exactly four preregistered positive-control tasks "
        "unless the user explicitly authorizes a larger arm."
    ),
    "kaggle_status": status,
    "aggregated_record_count": record_count,
    "aggregated_task_ids": sorted(task_ids),
    "marked_at_utc": datetime.now(timezone.utc).isoformat(),
}
(root / "PARTIAL_NON_QUALITY.json").write_text(json.dumps(marker, indent=2) + "\n")
PY

find "$output_root" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"$output_root/SHA256SUMS"
(cd "$output_root" && sha256sum -c SHA256SUMS >/dev/null)

echo "[$(date -Is)] canceled Kaggle arm archived as PARTIAL_NON_QUALITY at $output_root"
