#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
source_root=$repo/eval_out/qwen38_natural_brevity_canonical_gap_v1_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_natural_brevity_canonical_gap_v1_20260902
staging=${archive}.staging

[[ -s "$source_root/COMPLETE" && -s "$source_root/report.json" && -s "$source_root/pairs.jsonl" ]]
[[ ! -e "$archive" && ! -e "$staging" ]]
python3 - "$source_root/report.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
assert report["status"] == "COMPLETE"
assert report["decision"] == "SURFACE_FORM_DOMINATED_SKIP_DEDICATED_DPO"
assert report["counts"]["pairs"] == 29
assert report["counts"]["canonical_verification_failures"] == 0
assert report["canonical_code_token_saving_fraction"]["median"] < 0.15
PY

mkdir -p "$staging/results" "$staging/frozen"
install -m 0444 "$source_root/COMPLETE" "$source_root/report.json" \
  "$source_root/pairs.jsonl" "$staging/results/"
install -m 0444 \
  "$repo/scripts/analyze_qwen38_brevity_canonical_gap.py" \
  "$repo/scripts/archive_qwen38_natural_brevity_canonical_gap_20260902.sh" \
  "$repo/src/tests/test_analyze_qwen38_brevity_canonical_gap.py" \
  "$repo/docs/experiments/qwen38_natural_brevity_dpo_sweep_plan_20260902.json" \
  "$repo/eval_out/qwen38_natural_direct_dpo_brevity20_20260901/receipt.json" \
  "$repo/eval_out/qwen38_natural_direct_dpo_brevity20_20260901/SHA256SUMS" \
  "$staging/frozen/"
python3 - "$staging/provenance.json" <<'PY'
import json
import pathlib
import sys
import time

path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps({
    "schema_version": "qwen38-brevity-canonical-gap-archive-v1",
    "status": "complete",
    "created_unix": time.time(),
    "source_root": "eval_out/qwen38_natural_brevity_canonical_gap_v1_20260902",
    "label_scope": "public ARC-AGI-2 training only; host-side offline verification",
    "promotion_effect": "reject dedicated brevity DPO; retain compact SFT targets",
}, indent=2, sort_keys=True) + "\n")
PY
find "$staging" -type f ! -name SHA256SUMS ! -name AUDIT_COMPLETE -printf '%P\0' \
  | sort -z \
  | while IFS= read -r -d '' relative; do
      sha256sum "$staging/$relative" | sed "s#  $staging/#  #"
    done >"$staging/SHA256SUMS"
(cd "$staging" && sha256sum -c --quiet SHA256SUMS)
printf 'utc=%s\nstatus=complete\n' "$(date -u +%FT%TZ)" >"$staging/AUDIT_COMPLETE"
chmod -R a-w "$staging"
mv "$staging" "$archive"
(cd "$archive" && sha256sum -c --quiet SHA256SUMS)
sha256sum "$archive/SHA256SUMS"
