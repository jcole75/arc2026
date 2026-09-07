#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/qwen38_opencode_historical_task_stats_20260901
stage=${archive}.partial

[[ ! -e "$archive" && ! -e "$stage" ]]
mkdir -p "$stage/source_records" "$stage/provenance"
install -m 0444 \
  "$repo/eval_out/qwen38_opencode_historical_task_stats_20260901/result.json" \
  "$repo/eval_out/qwen38_opencode_shortest120_prepared_20260901/analysis.json" \
  "$repo/docs/experiments/qwen38_opencode_shortest120_panels_20260901.json" \
  "$stage/"
install -m 0444 \
  "$repo/eval_out/qwen38_double_luna_dev15_prepared/primary_full30.records.json" \
  "$repo/eval_out/qwen38_opencode_historical_task_stats_20260901/sources/b_pre24_aggregate.records.json" \
  "$repo/eval_out/qwen38_opencode_historical_task_stats_20260901/sources/b_pre32_aggregate.records.json" \
  "$stage/source_records/"
install -m 0444 \
  "$repo/scripts/analyze_qwen38_opencode_task_features.py" \
  "$repo/scripts/prepare_qwen38_opencode_shortest120_panels.py" \
  "$0" \
  "$stage/provenance/"

python3 - "$stage" "$repo/data/arc-agi-2_evaluation_challenges.json" "$repo/data/arc-agi-2_evaluation_solutions.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
challenge = Path(sys.argv[2])
solutions = Path(sys.argv[3])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

(root / "LABEL_PROTOCOL.json").write_text(
    json.dumps(
        {
            "status": "complete_offline_historical_analysis",
            "generation_used_test_labels": False,
            "ordering_features_use_test_labels": False,
            "offline_scorer_used_test_labels": True,
            "challenge_sha256": sha256(challenge),
            "solutions_sha256": sha256(solutions),
            "router_validation": "nested leave-one-task-out with inner LOO regularization selection",
        },
        indent=2,
        sort_keys=True,
    ) + "\n"
)
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}:
        rows.append(f"{sha256(path)}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n")
PY
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$stage/SHA256SUMS" >"$stage/AUDIT_COMPLETE"
mv "$stage" "$archive"
chmod -R a-w "$archive"
sha256sum "$archive/SHA256SUMS"
