#!/usr/bin/env bash
set -Eeuo pipefail

repo=/home/jcole75/arc2026
source_root=$repo/eval_out/w512_conjoint_verifier_formula_gate_20260830
archive=/media/jcole75/8T/arc2026-runs/w512_conjoint_verifier_formula_gate_v1_20260830
plan=$repo/docs/experiments/w512_conjoint_verifier_formula_gate_plan_20260830.json
ranker=$repo/scripts/rerank_w512_candidate_metrics.py
scorer=$repo/scripts/score_w512_formula_rankings.py

[[ ! -e "$archive" ]]
for path in "$plan" "$ranker" "$scorer" "$source_root/formula_rankings.json" \
  "$source_root/FORMULA_RANKINGS_RECEIPT.json" "$source_root/formula_gate_score.json"; do
  [[ -s "$path" ]]
done

python3 - "$plan" "$source_root/formula_rankings.json" \
  "$source_root/FORMULA_RANKINGS_RECEIPT.json" "$source_root/formula_gate_score.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
plan,rankings,receipt,score=map(Path,sys.argv[1:])
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
p=json.loads(plan.read_text()); r=json.loads(receipt.read_text()); s=json.loads(score.read_text())
assert p['frozen_before_solution_scoring'] is True
assert r['status']=='formula_rankings_frozen_without_query_labels'
assert r['selection_used_solution_labels'] is False
assert r['plan_sha256']==sha(plan) and r['rankings_sha256']==sha(rankings)
assert s['rankings_frozen_before_solution_access'] is True
assert s['confirmation_labels_used_for_selection'] is False
assert s['selected_formula']=='input_loss_mean'
assert abs(s['selected_full30']['hybrid_top2']['official_points']-18.666666666666668)<1e-9
PY

stage=$(mktemp -d "${archive}.staging.XXXXXX")
cleanup() { [[ ! -d "$stage" ]] || rm -rf -- "$stage"; }
trap cleanup EXIT
cp --reflink=auto "$plan" "$ranker" "$scorer" \
  "$source_root/formula_rankings.json" "$source_root/FORMULA_RANKINGS_RECEIPT.json" \
  "$source_root/formula_gate_score.json" "$stage/"
python3 - "$stage/README.md" <<'PY'
from pathlib import Path
import sys
Path(sys.argv[1]).write_text(
    '# W512 conjoint verifier formula gate\n\n'
    'Six score formulas were frozen before solution access. The formula was selected only '
    'by dev15 production-safe hybrid top-2 score; confirm15 was reported afterward. '
    'Input reconstruction loss mean was selected and scored 9.333/15 on dev15, '
    '9.333/15 on confirm15, and 18.667/30 overall while preserving the production '
    'primary candidate in attempt 1.\n'
)
PY
touch "$stage/AUDIT_COMPLETE"
(
  cd "$stage"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
  sha256sum -c --quiet SHA256SUMS
)
chmod -R a-w "$stage"
mv "$stage" "$archive"
stage=
printf '%s\n' "$archive"
