import importlib.util
from pathlib import Path
import numpy as np
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/drm_memory_paired_statistics.py'
    spec=importlib.util.spec_from_file_location('paired',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_tie_is_zero_not_equivalence_claim():
    a=np.full((3,6),.5)
    r=module().paired_group_summary(a,a,[[0,1,2],[3,4,5]],draws=1000)
    assert r['delta_points_ci95']==[0,0]
    assert r['independent_clusters']==2 and r['task_count']==6
    assert 'not equivalence' in r['interpretation']


def test_constant_group_gain_scales_to_official_points():
    r=module().paired_group_summary(np.zeros((3,6)),np.full((3,6),.5),[[0,1,2],[3,4,5]],draws=1000)
    assert r['mean_delta_points']==3 and r['delta_points_ci95']==[3,3]
    assert r['paired_seed_delta_points']==[3,3,3]


def test_shared_task_group_resampled_as_unit():
    a=np.zeros((3,6)); b=a.copy();b[:,:3]=1
    r=module().paired_group_summary(a,b,[[0,1,2],[3,4,5]],draws=2000)
    assert r['delta_points_ci95']==[0,6]


def test_rejects_missing_or_duplicate_tasks():
    with pytest.raises(ValueError):
        module().paired_group_summary(np.zeros((3,6)),np.zeros((3,6)),[[0,1,2],[2,3,4]])
