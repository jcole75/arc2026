#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/architects_llada_zero_agreement_earlystop2_local3090_20260901
stage=${archive}.partial
candidate=$repo/eval_out/architects_llada_step8_ttt16_zero_agreement_earlystop2_local3090_20260901
control=$repo/eval_out/architects_llada_step8_ttt16_zero_agreement_task85_control_local3090_20260901
reference=/media/jcole75/8T/arc2026-runs/architects_llada_arc15_hard81_100_confirm20_ttt16_r4_a8_b2_step16_gh200b_20260901

[[ -f "$candidate/COMPLETE" ]]
[[ -f "$control/COMPLETE" ]]
[[ -f "$candidate/INDEPENDENT_AUDIT.json" ]]
[[ ! -e "$archive" && ! -e "$stage" ]]
mkdir -p "$stage/candidate" "$stage/control" "$stage/provenance" "$stage/reference_receipts"

cp -a "$candidate/." "$stage/candidate/"
cp -a "$control/." "$stage/control/"
install -m 0444 \
  "$repo/scripts/run_architects_llada_ttt_curve.py" \
  "$repo/scripts/audit_architects_llada_zero_agreement_earlystop2.py" \
  "$repo/scripts/launch_local3090_architects_llada_step8_ttt16_zero_agreement_task85_control_20260901.sh" \
  "$repo/docs/experiments/architects_llada_step8_ttt16_zero_agreement_earlystop2_local3090_plan_20260901.json" \
  "$repo/docs/experiments/architects_llada_step8_ttt16_zero_agreement_task85_control_local3090_plan_20260901.json" \
  "$0" \
  "$stage/provenance/"
install -m 0444 \
  "$reference/run/run/run.json" \
  "$reference/run/run/submission_step_0.json" \
  "$reference/run/run/submission_step_16.json" \
  "$reference/SHA256SUMS" \
  "$reference/AUDIT_COMPLETE" \
  "$stage/reference_receipts/"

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
            "status": "complete_independently_audited",
            "generation_used_query_labels": False,
            "training_used_query_labels": False,
            "offline_scorer_used_query_labels": True,
            "shortcut_predicate": "all valid zero-shot query candidates agree",
            "shortcut_interpretation": "compute shortcut only, not correctness evidence",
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
