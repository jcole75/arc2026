import importlib.util
import json
from pathlib import Path
import pytest


def module(monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('study',scripts/'run_drm_memory_definitive_study.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_controller_refuses_overwrite(tmp_path,monkeypatch):
    m=module(monkeypatch)
    p=tmp_path/'existing.json'
    p.write_text('original')
    with pytest.raises(AssertionError):
        m.write(p,{'new':True})
    assert p.read_text()=='original'


def test_generation_verification_requires_all_six_arms(tmp_path,monkeypatch):
    m=module(monkeypatch)
    (tmp_path/'GENERATION_COMPLETE').write_text(json.dumps({'prediction_hashes':{}}))
    with pytest.raises(AssertionError):
        m.verify_generation(tmp_path)


def test_generic_native_command_keeps_original_settings():
    import ast
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    trees=[ast.parse((scripts/n).read_text()) for n in
           ['run_drm_memory_definitive_native_first.py','run_drm_memory_native_job.py']]
    commands=[next(n.value for n in ast.walk(t) if isinstance(n,ast.Assign)
                   and any(isinstance(x,ast.Name) and x.id=='cmd' for x in n.targets)) for t in trees]
    a,b=commands
    assert len(a.elts)==len(b.elts)
    for x,y in zip(a.elts,b.elts):
        if isinstance(x,ast.Constant) and x.value=='seed=20260905':
            assert isinstance(y,ast.JoinedStr)
        else:
            assert ast.dump(x)==ast.dump(y)
