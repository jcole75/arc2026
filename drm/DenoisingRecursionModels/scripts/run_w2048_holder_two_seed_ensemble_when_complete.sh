#!/usr/bin/env bash
set -Eeuo pipefail

# CPU-only post-hoc ensemble of the two independently trained static Holder
# policies. Ranking is fixed without labels; correctness is opened only after
# the materialized two-attempt submission exists.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
ROOT="${DRM_ROOT:-$BASE/repo_w2048_holder_static_replication_20260811}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
ORIGINAL_RUN="${DRM_ORIGINAL_RUN:-$BASE/runs/drm_w2048_source_high_oracle_holderpo_rl_20260810}"
REPLICATION_RUN="${DRM_REPLICATION_RUN:-$BASE/runs/drm_w2048_holderpo_static_p2_replication_20260811}"
WAIT_MARKER="${DRM_WAIT_MARKER:-$REPLICATION_RUN/HOLDER_STATIC_REPLICATION_TERMINAL}"
OUT="${DRM_OUTPUT_ROOT:-$REPLICATION_RUN/analysis/two_seed_ensemble_airv128}"
ORIGINAL="$ORIGINAL_RUN/evals/static_p2/airv128/step_50/evaluators/ARC/candidate_diagnostics.json"
REPLICATION="$REPLICATION_RUN/eval_airv128/step_50/evaluators/ARC/candidate_diagnostics.json"

while ! test -f "$WAIT_MARKER"; do
  echo "[$(date -Is)] waiting for completed static-Holder replication"
  sleep 60
done
for path in "$PY" "$ORIGINAL" "$REPLICATION"; do
  test -s "$path" || { echo "missing Holder ensemble input: $path" >&2; exit 1; }
done

mkdir -p "$OUT"
exec 9>"$OUT/launcher.lock"
flock -n 9 || { echo "another two-seed Holder ensemble owns the lock"; exit 0; }
exec > >(tee -a "$OUT/run.log") 2>&1
cd "$ROOT"
export PYTHONPATH="$ROOT"

bash -n scripts/run_w2048_holder_two_seed_ensemble_when_complete.sh
"$PY" -m py_compile scripts/materialize_arc_topk_ensemble.py \
  scripts/compare_materialized_arc_ensemble.py
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q \
  tests/test_materialize_arc_topk_ensemble.py \
  tests/test_compare_materialized_arc_ensemble.py \
  tests/test_w2048_holder_two_seed_ensemble_launcher.py

"$PY" scripts/materialize_arc_topk_ensemble.py \
  --input "holder/original_seed820081=$ORIGINAL" \
  --input "holder/replication_seed820181=$REPLICATION" \
  --source-top-k 2 --output-k 2 \
  --output "$OUT/submission.json" --report "$OUT/report.json"

for baseline in original replication; do
  path="$ORIGINAL"
  test "$baseline" = replication && path="$REPLICATION"
  "$PY" scripts/compare_materialized_arc_ensemble.py \
    --ensemble-report "$OUT/report.json" --baseline "$path" \
    --pass-k 2 --samples 100000 --seed 820181 \
    --output "$OUT/ensemble_minus_${baseline}_pass2.json"
done

"$PY" - "$OUT" <<'PY_SUMMARY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
report = json.load(open(root / "report.json"))
assert report["status"] == "complete"
assert report["method"] == "equal_source_vote_nonempty"
assert report["task_count"] == 220 and report["query_count"] == 272
assert len(report["sources"]) == 2 and report["output_k"] == 2
assert report["label_policy"] == (
    "ranking is label-blind; correctness opens only after every ranking is fixed"
)
metrics = report["posthoc_metrics"]
summary = {
    "schema_version": 1,
    "status": "complete",
    "protocol": "label-blind equal-source-vote ensemble of two static Holder seeds",
    "combined_pass@1": metrics["combined"]["pass"]["pass@1"]["evaluator_task_macro"],
    "combined_pass@2": metrics["combined"]["pass"]["pass@2"]["evaluator_task_macro"],
    "arc15_pass@2": metrics["arc15_hard100"]["pass"]["pass@2"]["evaluator_task_macro"],
    "arc2_pass@2": metrics["arc2_full120"]["pass"]["pass@2"]["evaluator_task_macro"],
    "comparisons": {},
}
for baseline in ("original", "replication"):
    path = root / f"ensemble_minus_{baseline}_pass2.json"
    payload = json.load(open(path))
    assert payload["status"] == "complete" and payload["pass_k"] == 2
    summary["comparisons"][baseline] = payload["results"]
for name in ("submission.json", "report.json"):
    summary[f"{name}_sha256"] = hashlib.sha256((root / name).read_bytes()).hexdigest()
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY_SUMMARY

touch "$OUT/HOLDER_TWO_SEED_ENSEMBLE_COMPLETE"
echo "[$(date -Is)] two-seed static Holder ensemble complete"
