#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/qwen38_previous_run_extended_stats_20260901
stage=${archive}.partial

[[ ! -e "$archive" && ! -e "$stage" ]]
mkdir -p "$stage/results" "$stage/provenance" "$stage/inputs"
install -m 0444 \
  "$repo/eval_out/qwen38_matched_historical_contrasts_20260901/result.json" \
  "$repo/eval_out/qwen38_shortest120_crosspanel_feature_stats_20260901.json" \
  "$stage/results/"
install -m 0444 \
  "$repo/scripts/analyze_qwen38_matched_historical_contrasts.py" \
  "$repo/scripts/analyze_qwen38_opencode_task_features.py" \
  "$repo/docs/experiments/qwen38_previous_run_routing_stats_20260901.md" \
  "$0" \
  "$stage/provenance/"
install -m 0444 \
  "$repo/eval_out/qwen38_opencode_quality_speed_frontier_20260901/result.json" \
  "/media/jcole75/8T/arc2026-runs/qwen38_opencode_historical_task_stats_20260901/analysis.json" \
  "$stage/inputs/"

python3 - "$stage" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

(root / "LABEL_PROTOCOL.json").write_text(
    json.dumps(
        {
            "status": "complete_offline_retrospective",
            "generation_used_test_labels": False,
            "ordering_features_use_test_labels": False,
            "offline_scorer_used_test_labels": True,
            "hidden_task_id_routing_allowed": False,
            "intended_use": "public experiment design and label-free runtime ordering",
        },
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)
rows = []
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}:
        rows.append(f"{sha256(path)}  {path.relative_to(root)}")
(root / "SHA256SUMS").write_text("\n".join(rows) + "\n", encoding="utf-8")
PY
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$stage/SHA256SUMS" >"$stage/AUDIT_COMPLETE"
mv "$stage" "$archive"
chmod -R a-w "$archive"
sha256sum "$archive/SHA256SUMS"
