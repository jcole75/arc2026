"""Independent post-generation audit. Never score a live or partial run."""
import json
from pathlib import Path

from verify_drm569_reproduction_settings import ROOT, verify


def score_complete(predictions, solutions):
    if set(predictions) != set(solutions):
        raise ValueError('Task coverage mismatch')
    points = 0.0
    hits = exact = errors = queries = 0
    for task, golds in solutions.items():
        rows = predictions[task]
        if len(rows) != len(golds) or not golds:
            raise ValueError(f'Query coverage mismatch: {task}')
        task_hits = 0
        for row, gold in zip(rows, golds, strict=True):
            if not isinstance(row, dict) or set(row) != {'attempt_1', 'attempt_2'}:
                raise ValueError(f'Invalid attempts: {task}')
            task_hits += any(row[a] == gold for a in ('attempt_1', 'attempt_2'))
            errors += not row['attempt_1'] and not row['attempt_2']
        points += task_hits / len(golds)
        hits += task_hits
        exact += task_hits == len(golds)
        queries += len(golds)
    return {'official_points': points, 'exact_tasks': exact, 'query_hits': hits,
            'queries': queries, 'both_empty_queries': errors}


def main():
    # These gates run before opening any solution file.
    assert (ROOT / 'COMPLETE').exists() and (ROOT / 'GENERATION_COMPLETE').exists()
    assert not (ROOT / 'FAILED').exists()
    settings = verify()
    report = json.loads((ROOT / 'output/run_report.json').read_text())
    assert report['status'] == 'complete'
    cohorts = report['cohorts']
    assert len(cohorts) == 10 and all(c['status'] == 'complete' for c in cohorts.values())
    ids = [t for c in cohorts.values() for t in c['task_ids']]
    challenges = json.loads((ROOT / 'arc-agi_test_challenges.json').read_text())
    assert len(ids) == len(set(ids)) == 30 and set(ids) == set(challenges)
    from prepare_drm_g3_airv128_replay import SOURCE
    predictions = json.loads((ROOT / 'submission.json').read_text())
    solutions = json.loads((SOURCE / 'suite/solutions.json').read_text())
    scores = score_complete(predictions, solutions)
    runner_result = json.loads((ROOT / 'result.json').read_text())
    assert abs(scores['official_points'] - runner_result['official_points_out_of_30']) < 1e-10
    print(json.dumps({'settings': settings, 'scores': scores,
        'actual_checkpoint_steps': {k: Path(c['adapted_checkpoint']).name for k,c in cohorts.items()},
        'owner_restore_record_present': (ROOT / 'OWNER_RESTORED').exists()}, indent=2))


if __name__ == '__main__':
    main()
