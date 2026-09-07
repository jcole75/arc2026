"""Label-free audit of completed DRM per-group to final-output integration."""
import argparse
import json
from pathlib import Path

from drm_submission_coverage import summarize_coverage


def audit(root, expected_gpus=4, minimum_groups_per_gpu=2):
    root = Path(root)
    report = json.loads((root / 'output/run_report.json').read_text())
    challenges = json.loads((root / 'arc-agi_test_challenges.json').read_text())
    submission = json.loads((root / 'submission.json').read_text())
    coverage = summarize_coverage(challenges, submission, report)
    if not coverage['full_drm_coverage']:
        raise ValueError('Incomplete DRM execution, regardless of process exit code')
    counts = {i: 0 for i in range(expected_gpus)}
    matched_queries = 0
    for name, cohort in report['cohorts'].items():
        if Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Unsafe cohort name')
        fingerprint = cohort['run_fingerprint']
        if len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint):
            raise ValueError('Invalid fingerprint')
        gpu = cohort['gpu']
        if type(gpu) is not int or gpu not in counts:
            raise ValueError('Unexpected GPU assignment')
        if cohort['status'] != 'complete':
            raise ValueError('Cached output cannot prove fresh multi-GPU execution')
        counts[gpu] += 1
        path = root / 'output/cohorts' / name / 'runs' / fingerprint / 'submission.json'
        group = json.loads(path.read_text())
        if set(group) != set(cohort['task_ids']):
            raise ValueError('Saved group output has incorrect task coverage')
        for task in cohort['task_ids']:
            if group[task] != submission[task]:
                raise ValueError(f'Final merge differs from saved group: {task}')
            matched_queries += len(group[task])
    if min(counts.values()) < minimum_groups_per_gpu:
        raise ValueError(f'Insufficient repeated GPU coverage: {counts}')
    return {'status': 'PASS_OUTPUT_INTEGRATION', 'coverage': coverage,
            'groups_per_gpu': counts, 'matched_query_rows': matched_queries,
            'not_proof_of_concurrent_gpu_activity': True,
            'additional_required_evidence': 'Timestamped per-device process/utilization trace',
            'scoring_performed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--expected-gpus', type=int, default=4)
    parser.add_argument('--minimum-groups-per-gpu', type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.expected_gpus, args.minimum_groups_per_gpu), indent=2))
