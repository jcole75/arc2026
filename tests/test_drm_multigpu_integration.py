import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_drm_multigpu_integration import audit


def fixture(root):
    challenges, submission, cohorts = {}, {}, {}
    for i in range(8):
        task, name = f't{i}', f'cohort_{i:04d}'
        row = [{'attempt_1': [[i]], 'attempt_2': [[0]]}]
        challenges[task] = {'test': [{}]}
        submission[task] = row
        cohorts[name] = {'task_ids': [task], 'gpu': i % 4, 'status': 'complete',
                         'run_fingerprint': 'a' * 64}
        path = root / 'output/cohorts' / name / 'runs' / ('a' * 64)
        path.mkdir(parents=True)
        (path / 'submission.json').write_text(json.dumps({task: row}))
    (root / 'arc-agi_test_challenges.json').write_text(json.dumps(challenges))
    (root / 'submission.json').write_text(json.dumps(submission))
    report = {'status': 'complete', 'cohorts': cohorts}
    (root / 'output/run_report.json').write_text(json.dumps(report))
    return submission, report


def test_all_outputs_integrated(tmp_path):
    fixture(tmp_path)
    assert audit(tmp_path)['matched_query_rows'] == 8


def test_overwrite_detected(tmp_path):
    submission, _ = fixture(tmp_path)
    submission['t2'][0]['attempt_1'] = [[9]]
    (tmp_path / 'submission.json').write_text(json.dumps(submission))
    with pytest.raises(ValueError, match='Final merge differs'):
        audit(tmp_path)


def test_partial_detected(tmp_path):
    _, report = fixture(tmp_path)
    report['cohorts']['cohort_0002']['status'] = 'failed'
    (tmp_path / 'output/run_report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='Incomplete DRM'):
        audit(tmp_path)
