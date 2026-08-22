#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_static_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
SOURCE="$BASE/data/eval_sources"
SEED="${DRM_EVAL_SEED:-20260808}"
PREFIX="$BASE/data/arc15_hard100_arc2_full120_nestedv1"
OUT8="${PREFIX}_aug8_seed${SEED}"
OUT16="${PREFIX}_aug16_seed${SEED}"
OUT32="${PREFIX}_aug32_seed${SEED}"
OUT64="${PREFIX}_aug64_seed${SEED}"
OUT128="${PREFIX}_aug128_seed${SEED}"
MARKER="$BASE/data/arc15_hard100_arc2_full120_nestedv1_seed${SEED}_COMPLETE"

cd "$ROOT"
export PYTHONPATH="$ROOT"

build_suite() {
  local budget="$1"
  local output="$2"
  if test -s "$output/eval_suite_manifest.json"; then
    echo "reusing completed AIRV-$budget suite: $output"
    return
  fi
  local staging="${output}.partial.$$"
  rm -rf "$staging"
  "$PY" dataset/build_arc_eval_suite.py \
    --arc2-challenges "$SOURCE/arc-agi-2_evaluation_challenges.json" \
    --arc2-solutions "$SOURCE/arc-agi-2_evaluation_solutions.json" \
    --arc2-group-name arc2_full120 \
    --arc15-challenges "$SOURCE/arc-agi-1-5_eval_set_100_hard_challenges.json" \
    --arc15-solutions "$SOURCE/arc-agi-1-5_eval_set_100_hard_solutions.json" \
    --arc15-group-name arc15_hard100 \
    --output-dir "$staging" --seed "$SEED" --num-aug "$budget"
  "$PY" - "$staging/eval_suite_manifest.json" "$budget" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
assert manifest["num_aug"] == int(sys.argv[2])
assert manifest["augmentation_rng_mode"] == "per_puzzle_v1"
assert manifest["task_groups"]["arc15_hard100"]["tasks"] == 100
assert manifest["task_groups"]["arc2_full120"]["tasks"] == 120
PY
  mv "$staging" "$output"
}

build_suite 8 "$OUT8"
build_suite 16 "$OUT16"
build_suite 32 "$OUT32"
build_suite 64 "$OUT64"
build_suite 128 "$OUT128"
"$PY" - "$OUT8" "$OUT16" "$OUT32" "$OUT64" "$OUT128" <<'PY'
import json, sys
from pathlib import Path
from scripts.audit_airv_prefix_consistency import audit_dataset_identifier_prefixes

roots = [Path(path) for path in sys.argv[1:]]
maximum = roots[-1]
results = {}
for root in roots[:-1]:
    budget = json.load(open(root / "eval_suite_manifest.json"))["num_aug"]
    result = audit_dataset_identifier_prefixes(root, maximum)
    assert result["task_groups"] == 220, result
    assert result["nested_prefix_groups"] == 220, result
    assert result["canonical_view_match_groups"] == 220, result
    assert result["is_nested_prefix"] is True, result
    results[str(budget)] = result
output = maximum.parent / "arc15_hard100_arc2_full120_nestedv1_prefix_audit.json"
output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
print(json.dumps(results, sort_keys=True))
PY
touch "$MARKER"
echo "nested full-suite AIRV datasets complete"
