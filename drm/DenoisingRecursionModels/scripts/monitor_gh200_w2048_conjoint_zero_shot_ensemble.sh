#!/usr/bin/env bash
set -euo pipefail

# Run a label-blind, hash-level self-ensemble diagnostic as soon as all three
# matched pre-TTT AIRV-32 candidate pools exist. This is CPU-only and cannot
# contend with the full evaluation's GPU sequence.

BASE="${DRM_BASE:-/lambda/nfs/east-3/arc2026-drm}"
TOOL_DIR="${DRM_ENSEMBLE_TOOL_DIR:-$BASE/analysis_tools/conjoint_zero_shot_ensemble_20260810}"
PY="${DRM_PYTHON:-$BASE/venv/bin/python}"
FULL_RUN="${DRM_FULL_RUN:-$BASE/runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808}"
RUN_ROOT="${DRM_ENSEMBLE_RUN_ROOT:-$FULL_RUN/analysis/zero_shot_self_ensemble}"
ANALYZER="$TOOL_DIR/analyze_heterogeneous_arc_ensemble.py"

SOURCE="$FULL_RUN/evals/zero_shot/source/airv32/step_1600000/evaluators/ARC/candidate_diagnostics.json"
CONTROL="$FULL_RUN/evals/zero_shot/matched_control/airv32/step_1650000/evaluators/ARC/candidate_diagnostics.json"
CONJOINT="$FULL_RUN/evals/zero_shot/input_denoising_lite/airv32/step_1650000/evaluators/ARC/candidate_diagnostics.json"

mkdir -p "$RUN_ROOT"
exec 9>"$RUN_ROOT/monitor.lock"
flock -n 9 || { echo "another zero-shot ensemble monitor owns the lock"; exit 0; }
exec > >(tee -a "$RUN_ROOT/monitor.log") 2>&1

test -s "$ANALYZER" || { echo "missing ensemble analyzer: $ANALYZER" >&2; exit 1; }
while ! test -s "$SOURCE" || ! test -s "$CONTROL" || ! test -s "$CONJOINT"; do
  echo "[$(date -Is)] waiting for source/control/conjoint pre-TTT diagnostics"
  sleep 30
done

"$PY" - "$SOURCE" "$CONTROL" "$CONJOINT" <<'PY_VALIDATE'
import json,sys
from collections import Counter

expected_queries = {'arc15_hard100': 100, 'arc2_full120': 172}
expected_tasks = {'arc15_hard100': 100, 'arc2_full120': 120}
for path in sys.argv[1:]:
    payload=json.load(open(path))
    queries=payload['queries']
    assert len(queries)==272,(path,len(queries))
    query_counts=Counter(q['task_group'] for q in queries)
    task_counts={
        group:len({q['task_name'] for q in queries if q['task_group']==group})
        for group in query_counts
    }
    assert query_counts==expected_queries,(path,query_counts)
    assert task_counts==expected_tasks,(path,task_counts)
    assert payload['pass_Ks']==[1,2,5,10,32],(path,payload['pass_Ks'])
PY_VALIDATE

sha256sum "$ANALYZER" "$SOURCE" "$CONTROL" "$CONJOINT" > "$RUN_ROOT/input_sha256.txt"

common=(
  --input "drm/source=$SOURCE"
  --input "drm/matched_control=$CONTROL"
  --input "drm/conjoint=$CONJOINT"
  --pass-k 1 --pass-k 2 --pass-k 5 --pass-k 10 --pass-k 32
)

"$PY" "$ANALYZER" "${common[@]}" \
  --expected-task-count 220 --expected-query-count 272 \
  --output "$RUN_ROOT/combined.json"
"$PY" "$ANALYZER" "${common[@]}" --task-group arc15_hard100 \
  --expected-task-count 100 --expected-query-count 100 \
  --output "$RUN_ROOT/arc15_hard100.json"
"$PY" "$ANALYZER" "${common[@]}" --task-group arc2_full120 \
  --expected-task-count 120 --expected-query-count 172 \
  --output "$RUN_ROOT/arc2_full120.json"

# Repeat using only each source's deployable top two. Historical diagnostics
# have hashes rather than grids, so this measures replay exactly but does not
# claim to materialize a new submission.
"$PY" "$ANALYZER" "${common[@]}" --source-top-k 2 \
  --expected-task-count 220 --expected-query-count 272 \
  --output "$RUN_ROOT/combined_top2_replay.json"

"$PY" - "$RUN_ROOT" <<'PY_SUMMARY'
import json,sys
from pathlib import Path

root=Path(sys.argv[1])
reports={name:json.loads((root/f'{name}.json').read_text()) for name in (
    'combined','arc15_hard100','arc2_full120','combined_top2_replay')}
primary='equal_source_vote'
summary={
    'status':'complete',
    'ranking_label_policy':'label-blind; correctness used only after ranking',
    'primary_prespecified_method':primary,
    'materialization_limit':reports['combined']['materialization_limit'],
    'reports':{},
}
for name,payload in reports.items():
    summary['reports'][name]={
        'task_count':payload['task_count'],
        'query_count':payload['query_count'],
        'source_top_k':payload.get('source_top_k'),
        'single_source':{
            source:metrics['pass']
            for source,metrics in payload['single_source_metrics'].items()
        },
        'primary_ensemble':payload['ensemble_metrics'][primary]['pass'],
        'retained_candidate_union_oracle':payload['oracle']['retained_candidate_union'],
        'candidate_overlap_label_free':payload['candidate_overlap_label_free'],
    }
(root/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
PY_SUMMARY

test -s "$RUN_ROOT/summary.json"
touch "$RUN_ROOT/ZERO_SHOT_SELF_ENSEMBLE_COMPLETE"
echo "[$(date -Is)] matched pre-TTT self-ensemble analysis complete"
