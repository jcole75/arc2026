#!/usr/bin/env bash
set -euo pipefail

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_conjoint50k_20260808}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
TOOL_DIR="${DRM_PAIR_AUDIT_TOOL_DIR:-$BASE/analysis_tools/pair_overlap_20260810}"
RUN_ROOT="${DRM_PAIR_AUDIT_RUN_ROOT:-$BASE/runs/drm_w2048_conjoint50k_pair_overlap_20260810}"
TEST_PUZZLES="${DRM_PAIR_AUDIT_TEST_PUZZLES:-$BASE/data/arc15_hard100_arc2_full120_aug0_seed20260808/test_puzzles.json}"

mkdir -p "$RUN_ROOT"
cd "$ROOT"
export PYTHONPATH="$ROOT"

for path in \
  "$TOOL_DIR/analyze_pretraining_pair_overlap.py" \
  "$TOOL_DIR/source_candidate_diagnostics.json" \
  "$TOOL_DIR/conjoint_candidate_diagnostics.json" \
  "$TEST_PUZZLES" \
  "$BASE/data/drm_pool_nvarc_v2_all_seed42/identifiers.json" \
  "$BASE/data/drm_pool_arc_mega_8m_seed1039/identifiers.json" \
  "$BASE/data/drm_pool_arc_gen_v2_all_seed2036/identifiers.json"; do
  test -s "$path" || { echo "missing pair-audit input: $path" >&2; exit 1; }
done

sha256sum \
  "$TOOL_DIR/analyze_pretraining_pair_overlap.py" \
  "$TOOL_DIR/source_candidate_diagnostics.json" \
  "$TOOL_DIR/conjoint_candidate_diagnostics.json" \
  "$TEST_PUZZLES" > "$RUN_ROOT/input_sha256.txt"

# This is a low-priority, memory-mapped CPU audit.  Explicit family selectors
# bound array reads to named task families rather than scanning every example
# in the roughly 100 GB pretraining mixture.
ionice -c 3 nice -n 19 "$PY" -u \
  "$TOOL_DIR/analyze_pretraining_pair_overlap.py" \
  --pool "nvarc_v2=$BASE/data/drm_pool_nvarc_v2_all_seed42" \
  --pool "arc_mega=$BASE/data/drm_pool_arc_mega_8m_seed1039" \
  --pool "arc_gen_v2=$BASE/data/drm_pool_arc_gen_v2_all_seed2036" \
  --test-puzzles "$TEST_PUZZLES" \
  --candidate "source=$TOOL_DIR/source_candidate_diagnostics.json" \
  --candidate "conjoint=$TOOL_DIR/conjoint_candidate_diagnostics.json" \
  --family-selector 'arc2_full120::981571dc=981571dc' \
  --family-selector 'arc2_full120::3a25b0d8=3a25b0d8' \
  --family-selector 'arc15_hard100::task_7=arc_one_point_five' \
  --family-selector 'arc15_hard100::task_30=arc_one_point_five' \
  --output "$RUN_ROOT/pair_overlap.json"

test -s "$RUN_ROOT/pair_overlap.json"
touch "$RUN_ROOT/PAIR_OVERLAP_AUDIT_COMPLETE"
echo "[$(date -Is)] selected-family pair-overlap audit complete"
