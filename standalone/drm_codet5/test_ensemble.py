import json
from copy import deepcopy

import pytest

from ensemble import challenge_only, choose, make_submission, valid_grid
from runtime import create_jobs, is_rerun, load_challenges, run
from ensemble import atomic_json


def tasks():
    return {'a': {'train': [{'input': [[1]], 'output': [[2]]}],
                  'test': [{'input': [[3]], 'output': [[9]]}, {'input': [[4]]}]},
            'b': {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[5]]}]}}


def test_solver_projection_removes_labels_and_untrusted_metadata():
    raw = tasks()
    raw['a']['solutions'] = [[[9]]]
    clean = challenge_only(raw)
    assert clean['a']['test'][0] == {'input': [[3]]}
    assert set(clean['a']) == {'train', 'test'}
    assert 'output' in raw['a']['test'][0]


@pytest.mark.parametrize('grid', [[], [[]], [[1], [1, 2]], [[True]], [[10]], [[-1]], [[1.0]]])
def test_invalid_grid(grid):
    assert not valid_grid(grid)


def test_one_each_skips_invalid_duplicates_and_uses_valid_sibling():
    candidates = {'drm2048': [{'grid': []}, {'grid': [[1]]}, {'grid': [[2]]}],
                  'drm1280': [{'grid': [[1]]}, {'grid': [[3]]}]}
    assert choose(candidates, ['drm2048', 'drm1280'], {}, 'one_each') == [[[1]], [[2]]]


def test_agreement_uses_model_ranks_not_raw_scores():
    candidates = {'a': [{'grid': [[1]], 'score': 1e30}, {'grid': [[2]], 'score': 0}],
                  'b': [{'grid': [[2]], 'score': -100}, {'grid': [[3]], 'score': -200}],
                  'c': [{'grid': [[3]], 'score': 3}, {'grid': [[2]], 'score': 2}]}
    result = choose(candidates, ['a', 'b', 'c'], {}, 'agreement_rank')
    modified = deepcopy(candidates)
    for items in modified.values():
        for item in items:
            item['score'] = -999999
    assert result[0] == [[2]]
    assert result == choose(modified, ['a', 'b', 'c'], {}, 'agreement_rank')


def test_partial_coverage_preserves_all_queries_and_reports_fallbacks():
    data = challenge_only(tasks())
    predictions = {'m': {'a': [[{'grid': [[6]]}]]}}
    submission, report = make_submission(data, predictions, ['m'], {}, 'one_each')
    assert len(submission['a']) == 2 and len(submission['b']) == 1
    assert report['predicted'] == 1 and report['fallback'] == 2
    assert submission['a'][0] == {'attempt_1': [[6]], 'attempt_2': [[6]]}


def test_hidden_challenges_override_visible_limits_and_labels(tmp_path, monkeypatch):
    visible, hidden = tmp_path / 'visible.json', tmp_path / 'hidden.json'
    visible.write_text(json.dumps({'a': tasks()['a']}))
    hidden.write_text(json.dumps(tasks()))
    config = {'visible_challenges': str(visible), 'hidden_challenges': str(hidden),
              'visible_task_limit': 1}
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'True')
    data, report = load_challenges(config)
    assert set(data) == {'a', 'b'} and report['hidden_rerun']
    assert all('output' not in t for task in data.values() for t in task['test'])


def test_cohorts_keep_siblings_together_and_interleave_models(tmp_path):
    config = {'priority': ['a', 'b'], 'models': {
        'a': {'enabled': True, 'group_size': 1}, 'b': {'enabled': True, 'group_size': 2}}}
    jobs = create_jobs(challenge_only(tasks()), config, tmp_path, 1000.)
    assert [p.parent.name for p in jobs] == ['a', 'b', 'a']
    first = json.loads((jobs[0] / 'job.json').read_text())
    assert len(first['challenges']['a']['test']) == 2
    assert first['query_labels_available'] is False


@pytest.mark.parametrize('value', ['false', '0', '', 'False'])
def test_false_rerun_flags(value):
    assert not is_rerun({'KAGGLE_IS_COMPETITION_RERUN': value})


def test_parent_keeps_predictions_when_worker_reports_failure(tmp_path, monkeypatch):
    import torch
    import runtime
    data_path = tmp_path / 'input.json'
    data_path.write_text(json.dumps(tasks()))
    monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(runtime.time, 'sleep', lambda seconds: None)

    class Worker:
        pid = 123456
        returncode = 1

        def __init__(self, command, **kwargs):
            from pathlib import Path
            job_path = Path(command[-1])
            job = json.loads(job_path.read_text())
            result = {key: [[{'grid': [[7]], 'score': 1.0}] for _ in task['test']]
                      for key, task in job['challenges'].items()}
            atomic_json(job_path.parent / 'candidates.json', result)

        def poll(self):
            return self.returncode

    monkeypatch.setattr(runtime.subprocess, 'Popen', Worker)
    config = {'visible_challenges': str(data_path), 'visible_task_limit': 0,
              'output_dir': str(tmp_path / 'run'), 'submission_path': str(tmp_path / 'submission.json'),
              'models': {'codet5': {'enabled': True, 'group_size': 1}},
              'priority': ['codet5'], 'weights': {}, 'selection': 'one_each',
              'runtime_seconds': 10, 'finalize_seconds': 1, 'max_gpus': 2,
              'strict_smoke': False}
    report = run(config)
    assert report['status'] == 'partial'
    assert len(report['jobs']) == 2 and all(j['status'] == 'failed' for j in report['jobs'])
    assert report['coverage']['predicted'] == 3 and report['coverage']['fallback'] == 0
    submission = json.loads((tmp_path / 'submission.json').read_text())
    assert submission['a'][1]['attempt_1'] == [[7]]


def test_config_never_uses_smoke_budgets_in_hidden_rerun(monkeypatch):
    from config import resolved_config
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'true')
    full = resolved_config()
    assert full['models']['drm2048']['steps'] == 3500
    assert full['models']['codet5']['ttt_items'] == 11250
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'false')
    smoke = resolved_config()
    assert smoke['models']['drm2048']['steps'] == 8
    assert smoke['models']['codet5']['ttt_items'] == 64
