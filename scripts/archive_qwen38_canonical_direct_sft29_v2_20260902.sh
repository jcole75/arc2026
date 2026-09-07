#!/usr/bin/env bash
set -euo pipefail

repo=/home/jcole75/arc2026
source_root=$repo/eval_out/qwen38_canonical_direct_sft29_v2_20260902
archive=/media/jcole75/8T/arc2026-runs/qwen38_canonical_direct_sft29_v2_20260902
staging=${archive}.staging

[[ -s "$source_root/COMPLETE" && -s "$source_root/receipt.json" ]]
[[ -s "$source_root/train.jsonl" && -s "$source_root/validation.jsonl" ]]
[[ -s "$source_root/selection.jsonl" && -s "$source_root/SHA256SUMS" ]]
[[ ! -e "$archive" && ! -e "$staging" ]]
(cd "$source_root" && sha256sum -c --quiet SHA256SUMS)
python3 - "$source_root/receipt.json" <<'PY'
import json
import sys

receipt = json.load(open(sys.argv[1]))
assert receipt["schema_version"] == "qwen38-canonical-direct-sft-v2"
assert receipt["status"] == "PASS"
assert receipt["gate"]["passed"] is True
assert receipt["counts"] == {
    "source_candidates": 82,
    "exact_tasks": 29,
    "train_tasks": 23,
    "validation_tasks": 6,
}
assert receipt["policy"]["canonicalization_is_behavior_preserving_and_reverified"]
assert receipt["policy"]["evaluation_or_holdout_labels_used"] is False
PY

mkdir -p "$staging/results" "$staging/frozen"
install -m 0444 "$source_root/COMPLETE" "$source_root/receipt.json" \
  "$source_root/train.jsonl" "$source_root/validation.jsonl" \
  "$source_root/selection.jsonl" "$source_root/SHA256SUMS" "$staging/results/"
install -m 0444 \
  "$repo/scripts/build_qwen38_canonical_direct_sft_corpus.py" \
  "$repo/scripts/train_qwen38_natural_direct_sft_checkpoint_arm.py" \
  "$repo/scripts/archive_qwen38_canonical_direct_sft29_v2_20260902.sh" \
  "$repo/src/tests/test_build_qwen38_canonical_direct_sft_corpus.py" \
  "$repo/src/tests/test_train_qwen38_natural_direct_sft_checkpoint_arm.py" \
  "$repo/docs/experiments/qwen38_natural_direct_sft_checkpoint_plan_20260902.json" \
  "$repo/eval_out/qwen38_canonical_brevity_redesign_v1_20260902/report.json" \
  "$repo/eval_out/qwen38_canonical_brevity_redesign_v1_20260902/COMPLETE" \
  "$staging/frozen/"
python3 - "$staging/provenance.json" <<'PY'
import json
import pathlib
import sys
import time

path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps({
    "schema_version": "qwen38-canonical-direct-sft29-archive-v2",
    "status": "complete",
    "created_unix": time.time(),
    "source_root": "eval_out/qwen38_canonical_direct_sft29_v2_20260902",
    "label_scope": "public ARC-AGI-2 training only; host-side post-generation verification",
    "purpose": "compact exact-program SFT checkpoint gate; not promoted without fresh generation and matched harness evidence",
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
