"""Label-free terminal coverage checks for DRM notebook packaging."""


def summarize_coverage(challenges, submission, report):
    if set(submission) != set(challenges):
        raise ValueError('Submission task coverage differs from active challenges')
    counts = dict(tasks=len(challenges), queries=0, both_empty=0, missing_second=0)
    for task, challenge in challenges.items():
        rows = submission[task]
        if len(rows) != len(challenge['test']):
            raise ValueError(f'Query count mismatch: {task}')
        for row in rows:
            if set(row) != {'attempt_1', 'attempt_2'}:
                raise ValueError(f'Attempt keys mismatch: {task}')
            for grid in row.values():
                if grid == []:
                    continue
                if (not isinstance(grid, list) or not 1 <= len(grid) <= 30
                        or not all(isinstance(r, list) for r in grid)
                        or not 1 <= len(grid[0]) <= 30
                        or any(len(r) != len(grid[0]) for r in grid)
                        or any(type(v) is not int or not 0 <= v <= 9 for r in grid for v in r)):
                    raise ValueError(f'Invalid grid: {task}')
            counts['queries'] += 1
            counts['both_empty'] += not row['attempt_1'] and not row['attempt_2']
            counts['missing_second'] += bool(row['attempt_1']) and not row['attempt_2']
    cohorts = report['cohorts']
    ids = [t for c in cohorts.values() for t in c['task_ids']]
    if len(ids) != len(set(ids)) or set(ids) != set(challenges):
        raise ValueError('Cohort task partition mismatch')
    incomplete = {k: c['status'] for k, c in cohorts.items()
                  if c['status'] not in {'complete', 'reused_submission'}}
    counts['incomplete_cohorts'] = incomplete
    counts['full_drm_coverage'] = not incomplete and report['status'] == 'complete'
    # Valid-shaped fallback predictions are not evidence that DRM ran.
    return counts
