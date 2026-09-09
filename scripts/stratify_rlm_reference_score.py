#!/usr/bin/env python3
"""Host-only provenance stratification of a completed, already-scored reference.

These descriptive groups are not new promotion panels or solver feedback.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def stratify(status, provenance):
    if status.get('status') != 'complete':
        raise ValueError('Only a completed frozen reference can be stratified here')
    rows = status['rows']
    if len({r['task_id'] for r in rows}) != len(rows):
        raise ValueError('Expected exactly one task-macro row per task')
    if len(rows) != status['expected_tasks'] or not all(r.get('complete') for r in rows):
        raise ValueError('Incomplete task coverage')
    exposure = set()
    for group in provenance['known_exposure_sets'].values():
        exposure.update(group['task_ids'])
    groups = []
    for exposed, name in [(True, 'known_learning_collection_or_validation_history'),
                          (False, 'no_such_history_found_in_audited_artifacts')]:
        selected = [r for r in rows if (r['task_id'] in exposure) == exposed]
        points1 = sum(r['official_top1_points'] for r in selected)
        points2 = sum(r['official_top2_points'] for r in selected)
        groups.append({'name': name, 'tasks': len(selected),
                       'queries': sum(r['query_count'] for r in selected),
                       'task_ids': sorted(r['task_id'] for r in selected),
                       'official_top1_points': points1, 'official_top2_points': points2,
                       'official_top1_rate': points1 / len(selected) if selected else None,
                       'official_top2_rate': points2 / len(selected) if selected else None})
    for key in ('official_top1_points', 'official_top2_points'):
        if abs(sum(g[key] for g in groups) - status[key]) > 1e-9:
            raise ValueError('Strata do not reconcile to the frozen total')
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status', type=Path, required=True)
    p.add_argument('--provenance', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    status_raw, audit_raw = args.status.read_bytes(), args.provenance.read_bytes()
    status, audit = json.loads(status_raw), json.loads(audit_raw)
    result = {'schema': 'rlm-reference-provenance-score-strata-v1',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'run_id': status['run_id'],
              'status_sha256': hashlib.sha256(status_raw).hexdigest(),
              'provenance_sha256': hashlib.sha256(audit_raw).hexdigest(),
              'source_status': str(args.status), 'source_provenance': str(args.provenance),
              'cohorts_use_query_scores': False,
              'groups': stratify(status, audit),
              'limits': ['Groups describe known research history, not proven weight-training overlap.',
                         'Absence of exposure evidence is not proof of no exposure or no pretraining overlap.',
                         'Both groups contain previously evaluated tasks; neither is a historically untouched holdout.',
                         'These post-run descriptive subsets are not new randomly sampled promotion panels.',
                         'No per-group standalone runtime is measured; tasks shared one concurrent run.']}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['groups']))


if __name__ == '__main__':
    main()
