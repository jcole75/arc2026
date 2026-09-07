#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
archive=/media/jcole75/8T/arc2026-runs/w512_source_economics_v1_20260831
plan=$repo/docs/experiments/w512_source_economics_plan_20260831.json
analyzer=$repo/scripts/analyze_w512_source_economics.py
result=$repo/eval_out/w512_source_economics_20260831/result.json

cd "$repo"
[[ ! -e "$archive" && -s "$plan" && -s "$analyzer" && -s "$result" ]]
ruff check "$analyzer"
python3 -m py_compile "$analyzer"
python3 "$analyzer" --plan "$plan" --output "$result"

stage=$(mktemp -d "${archive}.staging.XXXXXX")
cleanup() { [[ ! -d "$stage" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
cp --reflink=auto "$plan" "$analyzer" "$result" "$stage/"
python3 - "$stage" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
plan = json.loads((root / "w512_source_economics_plan_20260831.json").read_text())
result = json.loads((root / "result.json").read_text())

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

receipt = {
    "format_version": 1,
    "protocol": plan["protocol"],
    "plan_sha256": digest(root / "w512_source_economics_plan_20260831.json"),
    "analyzer_sha256": digest(root / "analyze_w512_source_economics.py"),
    "result_sha256": digest(root / "result.json"),
    "result_plan_sha256": result["plan_sha256"],
    "candidate_selection_was_label_free": result["candidate_selection_was_label_free"],
    "retrospective_scoring_uses_solution_labels": result["retrospective_scoring_uses_solution_labels"],
    "input_sha256": {
        key: digest(value)
        for key, value in plan["inputs"].items()
        if not key.endswith("_sha256")
    },
}
for key, value in receipt["input_sha256"].items():
    if value != plan["inputs"][f"{key}_sha256"]:
        raise SystemExit(f"input hash drift: {key}")
(root / "audit_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
PY
touch "$stage/AUDIT_COMPLETE"
(cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
(cd "$stage" && sha256sum -c --quiet SHA256SUMS)
chmod -R a-w "$stage"
mv "$stage" "$archive"
trap - EXIT
printf 'archived=%s\nsha256sums_sha256=%s\n' "$archive" "$(sha256sum "$archive/SHA256SUMS" | awk '{print $1}')"
