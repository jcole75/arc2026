#!/usr/bin/env bash
set -euo pipefail

# CPU-only postprocessor for the matched conjoint full evaluation. It waits for
# the evaluator's authoritative completion marker and then recomputes every
# candidate arm on the ARC-2 task-id-absent slice.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_eval_anneal_20260809}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
RUN_ROOT="${DRM_RUN_ROOT:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
IDENTIFIERS="${DRM_NVARC_IDENTIFIERS:-$BASE/data/drm_pool_nvarc_v2_all_seed42/identifiers.json}"
TEST_PUZZLES="${DRM_TEST_PUZZLES:-$BASE/data/arc15_hard100_arc2_full120_aug32_seed20260808/test_puzzles.json}"
COMPLETE="$RUN_ROOT/CONJOINT_50K_FULL_EVAL_COMPLETE"
OUTPUT="$RUN_ROOT/pretraining_eval_id_overlap.json"
MARKER="$RUN_ROOT/PRETRAINING_EVAL_OVERLAP_AUDIT_COMPLETE"
EXPECTED_IDENTIFIERS_SHA256=79849b4b7f8d8e4e3cde8075a8961ace3bb4f75f67ed3cc79675490023648153

cd "$ROOT"
export PYTHONPATH="$ROOT"

while ! test -f "$COMPLETE"; do
  echo "[$(date -Is)] waiting for complete conjoint full evaluation"
  sleep 60
done

test -s "$IDENTIFIERS"
test -s "$TEST_PUZZLES"
echo "$EXPECTED_IDENTIFIERS_SHA256  $IDENTIFIERS" | sha256sum -c -

mapfile -t diagnostics < <(
  find "$RUN_ROOT/evals" -type f -path '*/evaluators/ARC/candidate_diagnostics.json' \
    | sort
)
if test "${#diagnostics[@]}" -ne 8 && test "${#diagnostics[@]}" -ne 12; then
  echo "expected 8 AIRV-32 diagnostics, optionally plus 4 AIRV-128; found ${#diagnostics[@]}" >&2
  exit 1
fi

candidate_args=()
for path in "${diagnostics[@]}"; do
  relative="${path#"$RUN_ROOT/evals/"}"
  label="${relative%/evaluators/ARC/candidate_diagnostics.json}"
  label="${label//\//__}"
  candidate_args+=(--candidate "$label=$path")
done

"$PY" scripts/analyze_pretraining_eval_overlap.py \
  --identifiers "$IDENTIFIERS" \
  --test-puzzles "$TEST_PUZZLES" \
  --task-group arc2_full120 \
  "${candidate_args[@]}" \
  --output "$OUTPUT"

"$PY" - "$OUTPUT" "${#diagnostics[@]}" <<'PY_VALIDATE'
import json
import sys

path, expected_arm_count = sys.argv[1:]
report = json.load(open(path))
assert report["audit_level"] == "exact_delimited_task_id"
assert report["evaluation_task_count"] == 120
assert report["identifier_present_task_count"] == 90
assert report["identifier_absent_task_count"] == 30
assert len(report["identifier_absent_task_ids"]) == 30
arms = report["identifier_absent_candidate_metrics"]
assert len(arms) == int(expected_arm_count)
for label, metrics in arms.items():
    assert metrics["task_count"] == 30, label
    assert metrics["query_count"] == 50, label
PY_VALIDATE

sha256sum "$OUTPUT" > "$OUTPUT.sha256"
touch "$MARKER"
echo "[$(date -Is)] conjoint pretraining/evaluation overlap audit complete"
