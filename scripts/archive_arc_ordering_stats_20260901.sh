#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/arc_ordering_stats_20260901
stage=${archive}.partial

[[ ! -e "$archive" && ! -e "$stage" ]]
mkdir -p "$stage/results" "$stage/provenance" "$stage/decision"
install -m 0444 \
  "$repo/eval_out/qwen38_opencode_schedule_policy_stats_20260901/result.json" \
  "$stage/results/qwen38_opencode_schedule_policy_stats.json"
install -m 0444 \
  "$repo/eval_out/nvarc93k_runtime_ordering_stats_20260901/result.json" \
  "$stage/results/nvarc93k_runtime_ordering_stats.json"
install -m 0444 \
  "$repo/scripts/analyze_qwen38_opencode_schedule_policies.py" \
  "$repo/scripts/analyze_nvarc93k_runtime_ordering.py" \
  "$repo/scripts/create_nvarc93k_visible_lpt_notebook.py" \
  "$0" \
  "$stage/provenance/"
install -m 0444 \
  "$repo/docs/experiments/nvarc93k_visible_lpt_candidate_freeze_20260901.json" \
  "$repo/docs/experiments/kaggle_next_submission_decision_20260901.md" \
  "$stage/decision/"
python3 - "$stage" <<'PY'
from __future__ import annotations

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
            "generation_used_test_labels": False,
            "ordering_features_used_test_outputs": False,
            "offline_scoring_used_solution_labels": True,
            "deployment_policies_are_label_safe": True,
            "absolute_hardware_timing_transfer_claimed": False,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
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
