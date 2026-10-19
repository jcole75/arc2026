import importlib
from pathlib import Path

import pytest


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_rlvr_matched_dev32_20260922')


def test_dev32_missing_outputs_remain_in_official_denominator(monkeypatch):
    module=load(monkeypatch)
    panel={'a':{'test':[{},{}]},'b':{'test':[{}]}}
    gold={'a':[[[1]],[[2]]],'b':[[[3]]]}
    result=module.score_submission(panel,gold,{'a':[{'attempt_1':[[1]],'attempt_2':[[1]]}]})
    assert result['total_outputs']==3
    assert result['correct_top1']==result['correct_top2']==1


def test_dev32_top2_and_grid_type_are_exact(monkeypatch):
    module=load(monkeypatch)
    result=module.score_submission({'a':{'test':[{}]}},{'a':[[[1]]]},
        {'a':[{'attempt_1':[[True]],'attempt_2':[[1]]}]})
    assert result['correct_top1']==0 and result['correct_top2']==1


def test_dev32_rejects_foreign_task(monkeypatch):
    module=load(monkeypatch)
    with pytest.raises(ValueError,match='foreign'):
        module.score_submission({'a':{'test':[{}]}},{'a':[[[1]]]}, {'b':[]})
