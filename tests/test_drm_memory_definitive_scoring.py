import importlib.util
from pathlib import Path
import pytest
import json


def load(monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec=importlib.util.spec_from_file_location('score_study',scripts/'score_drm_memory_definitive_study.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_scorer_requires_global_completion_before_solutions(tmp_path,monkeypatch):
    m=load(monkeypatch)
    with pytest.raises(FileNotFoundError,match='ALL_GENERATION_COMPLETE'):
        m.score(tmp_path,tmp_path/'must_not_open_solutions.json')


def test_grid_coverage_distinguishes_missing_and_malformed(monkeypatch):
    m=load(monkeypatch)
    assert m.valid_grid([[0,9],[1,2]])
    for invalid in ([],[[]],[[1],[1,2]],[[True]],[[10]],[[1.0]],[[0]]*31):
        assert not m.valid_grid(invalid)


def test_full_shape_synthetic_scoring_and_costs(tmp_path,monkeypatch):
    # This tests scoring arithmetic, not the separately tested artifact auditor.
    m=load(monkeypatch)
    def put(path,value):
        path.write_text(json.dumps(value))
    groups=[[f'task{i*3+j}' for j in range(3)] for i in range(16)]
    seeds=[20260905,20260906,20260907]
    panel={t:{'train':[],'test':[{'input':[[0]]},{'input':[[0]]}]} for group in groups for t in group}
    digest=m.hashlib.sha256(json.dumps(panel,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    put(tmp_path/'challenges.json',panel)
    script=Path(m.__file__)
    put(tmp_path/'execution_scripts.json',{script.name:m.sha(script)})
    put(tmp_path/'ALL_GENERATION_COMPLETE',dict(groups=16,seeds=3,arms=6))
    put(tmp_path/'panel_manifest.json',dict(groups=groups,paired_seeds=seeds,
        query_count=96,panel_content_sha256=digest))
    timings=[dict(arm=a.removesuffix('_standard'),eval_seconds=2,
                  training_seconds=0 if '_frozen_' in a else 1) for a in m.ARMS]
    audited=dict(timings=timings)
    calls=[]
    def fake_audit(stage):
        calls.append(stage)
        return audited
    monkeypatch.setattr(m,'audit_group',fake_audit)
    for seed in seeds:
        for group,tasks in enumerate(groups):
            stage=tmp_path/f'comparison_seed{seed}_group{group:02d}'
            stage.mkdir()
            put(stage/'STRUCTURAL_AUDIT.json',audited)
            put(stage/'GENERATION_COMPLETE',dict(wall_seconds=200))
            put(stage/'job.json',dict(seed=seed,cohort=dict(task_ids=tasks),panel_content_sha256=digest))
            put(tmp_path/f'native_seed{seed}_group{group:02d}_audit.json',dict(wall_seconds=100))
            for arm in m.ARMS:
                put(stage/f'submission_{arm}.json',{t:[
                    dict(attempt_1=[[0]],attempt_2=[[1]] if arm=='ttt_memory_standard' else [[0]]),
                    dict(attempt_1=[[0]],attempt_2=[[0]])] for t in tasks})
    solutions=tmp_path/'solutions.json'
    put(solutions,{t:[[[1]],[[2]]] for group in groups for t in group})
    result=m.score(tmp_path,solutions)
    assert len(calls)==48
    score=result['scores']['ttt_memory_standard'][0]['metrics']
    assert score['top1']['official_points']==0
    assert score['top2']==dict(official_points=24,exact_tasks=0,query_hits=48)
    assert result['comparisons']['primary_memory_after_ttt']['top2']['mean_delta_points']==24
    assert result['actual_stage_wall_seconds']==14400
    assert result['costs']['base_frozen_standard']['per_seed_total_seconds']==32
    assert result['costs']['ttt_memory_standard']['per_seed_total_seconds']==1648
    assert result['promotion'] is False
    assert result['scores']['ttt_memory_standard'][0]['output_coverage']==dict(
        queries=96,valid_attempt1=96,valid_attempt2=96,both_empty=0,malformed_nonempty_slots=0)
    put(tmp_path/'execution_scripts.json',{script.name:'tampered'})
    with pytest.raises(AssertionError):
        m.score(tmp_path,tmp_path/'absent_solutions.json')
