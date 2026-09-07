import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest
from scripts import run_arc_pseudocode as runner


def test_fast_limits_and_no_diversity_retry(tmp_path, monkeypatch):
    responses = [{'hypotheses':[{'pseudocode':'copy'},{'pseudocode':'reflect'}]},
                 {'outputs':[[[1]]]}, {'outputs':[[[1]]]}]
    calls=[]
    def request(req, timeout):
        calls.append(json.loads(req.data))
        assert timeout <= 240
        return BytesIO(json.dumps({'choices':[{'message':{'content':json.dumps(responses.pop(0))}}]}).encode())
    monkeypatch.setattr(runner.urllib.request,'urlopen',request)
    args=SimpleNamespace(root=tmp_path,replicate=0,base_url='http://fake',task_budget=240,
                         hypothesis_tokens=2048,grid_tokens=4096,no_diversity_retry=True,hypothesis_thinking_tokens=4096,grid_thinking_tokens=2048)
    rows=runner.solve('abcdef01',{'train':[],'test':[{'input':[[1]]}]},args,time.time()+1800)
    assert [c['max_tokens'] for c in calls]==[6144,6144,6144]
    assert rows[0]['duplicate_second'] and rows[0]['attempt_2']==[]


def test_screen_rejects_invalid_probabilities_and_times(monkeypatch):
    monkeypatch.setitem(sys.modules,'run_arc_pseudocode',runner)
    spec=importlib.util.spec_from_file_location('efficiency',Path(__file__).parents[1]/'scripts/run_arc_efficiency.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for value in [{'solve_probability':True,'expected_seconds':20},
                  {'solve_probability':float('nan'),'expected_seconds':20},
                  {'solve_probability':.8,'expected_seconds':0},
                  {'solve_probability':1.1,'expected_seconds':20}]:
        with pytest.raises(ValueError):module.valid_estimate(value)
    assert module.valid_estimate({'solve_probability':.8,'expected_seconds':120})['solve_probability']==.8
