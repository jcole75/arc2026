import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from create_drm_audited_candidate import build


def load(tmp_path, monkeypatch):
    monkeypatch.delenv('KAGGLE_IS_COMPETITION_RERUN', raising=False)
    env = {'__name__': 'test_notebook'}
    exec(compile(build(), '<candidate>', 'exec'), env)
    env['WORKING_ROOT'] = tmp_path
    env['USER_CONFIG']['DRM_OUTPUT_DIR'] = str(tmp_path / 'output')
    env['USER_CONFIG']['DRM_SUBMISSION_PATH'] = str(tmp_path / 'submission.json')
    return env


def test_public_no_solver(tmp_path, monkeypatch):
    env = load(tmp_path, monkeypatch)
    def forbidden():
        raise AssertionError('Public smoke started pipeline')
    env['run_drm_pipeline'] = forbidden
    assert env['main']() == 0
    assert json.loads((tmp_path / 'visible_smoke.json').read_text())['solver_started'] is False


@pytest.mark.parametrize('status', ['complete', 'failed'])
def test_hidden_coverage(tmp_path, monkeypatch, status):
    env = load(tmp_path, monkeypatch)
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', 'true')
    monkeypatch.setenv('DRM_TTT_MAX_STEPS', '1')
    def pipeline():
        assert env['os'].environ['DRM_TTT_MAX_STEPS'] == '1750'
        (tmp_path / 'output').mkdir()
        challenge = tmp_path / 'arc-agi_test_challenges.json'
        challenge.write_text(json.dumps({'a': {'test': [{}]}}))
        (tmp_path / 'submission.json').write_text(json.dumps({'a': [{'attempt_1': [[1]], 'attempt_2': [[2]]}]}))
        (tmp_path / 'output/run_report.json').write_text(json.dumps({
            'status': status, 'challenge_path': str(challenge),
            'cohorts': {'g': {'task_ids': ['a'], 'status': status}}}))
    env['run_drm_pipeline'] = pipeline
    assert env['main']() == 0
    assert json.loads((tmp_path / 'coverage_audit.json').read_text())['full_drm_coverage'] == (status == 'complete')
    assert (tmp_path / 'submission.json').exists()
    assert not (tmp_path / 'visible_smoke.json').exists()


def test_hash_mismatch(tmp_path, monkeypatch):
    env = load(tmp_path, monkeypatch)
    env['EXPECTED_RUNTIME_HASHES'] = {'file.py': '0' * 64}
    (tmp_path / 'file.py').write_text('bad')
    with pytest.raises(RuntimeError, match='runtime mismatch'):
        env['verify_runtime'](tmp_path)
