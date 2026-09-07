import importlib.util
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('audit_drm569_terminal', SCRIPTS / 'audit_drm569_terminal.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_task_macro_not_query_micro():
    pred = {'a': [{'attempt_1': [[1]], 'attempt_2': []},
                  {'attempt_1': [], 'attempt_2': []}],
            'b': [{'attempt_1': [], 'attempt_2': [[3]]}]}
    result = module.score_complete(pred, {'a': [[[1]], [[2]]], 'b': [[[3]]]})
    assert result == {'official_points': 1.5, 'exact_tasks': 1,
                      'query_hits': 2, 'queries': 3, 'both_empty_queries': 1}


@pytest.mark.parametrize('pred', [{}, {'a': []}, {'a': [{'attempt_1': [[1]]}]}])
def test_rejects_missing_coverage_or_slots(pred):
    with pytest.raises(ValueError):
        module.score_complete(pred, {'a': [[[1]]]})


def test_live_run_refused_before_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    with pytest.raises(AssertionError):
        module.main()
