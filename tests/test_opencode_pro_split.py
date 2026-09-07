import pytest
from scripts.audit_opencode_pro_split import validate


def fixture():
    split={'training_pool_ids':['a'],'development_ids':['b'],'confirmation_ids':['c'],
           'excluded_ids':['z'],'pilot_ids':['a'],'historical_coverage':'bounded'}
    data={k:{'train':[{'input':[[i]],'output':[[i+1]]}]} for i,k in enumerate('abc')}
    return split,data


def test_disjoint_ids_are_not_enough_when_demonstrations_repeat():
    split,data=fixture()
    data['b']=data['a']
    with pytest.raises(ValueError,match='demonstration-set leakage'):validate(split,data,[])


def test_official_eval_and_historical_exclusions_fail_closed():
    split,data=fixture()
    with pytest.raises(ValueError,match='official evaluation overlap'):validate(split,data,['a'])
    split['excluded_ids'].append('b')
    with pytest.raises(ValueError,match='historical exclusion overlap'):validate(split,data,[])


def test_reports_limits_of_exact_duplicate_check():
    split,data=fixture()
    result=validate(split,data,[])
    assert result['status']=='PASS'
    assert result['mechanism_family_disjointness'].startswith('not established')
