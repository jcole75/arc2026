import copy
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from select_opencode_student_policy import select


def fixture():
    mapping={'base':['b0','b1'],'champion':['c0','c1'],'adapters':{'7':['a0','a1'],'14':['z0','z1']},'handoff':['h0','h1']}
    scores={'results':{},'arm_metadata':{}};audit={'arms':{}}
    for prefix,score in [('b',.4),('c',.5),('a',.6),('z',.55),('h',.7)]:
        for replicate in (0,1):
            name=prefix+str(replicate)
            scores['results'][name]=[{'cutoff_seconds':3600,'task_macro':score}]
            scores['arm_metadata'][name]={'replicate':replicate,'kind':'champion' if prefix=='c' else 'compact','observed_completion_seconds':1000}
            audit['arms'][name]={'protocol_clean':True}
    return scores,audit,mapping


def test_select_standalone_separately_from_handoff():
    scores,audit,mapping=fixture();result=select(scores,audit,mapping)
    assert result['selected_standalone_adapter']=='7'
    assert result['escalation_student_policy']=='adapter-7'
    assert result['latent_prerequisite_observed'] and not result['promoted']
    scores['results']['a1'][0]['task_macro']=.3
    assert select(scores,audit,mapping)['selected_standalone_adapter']=='14'


def test_no_gain_falls_back_to_base_but_dirty_protocol_blocks():
    scores,audit,mapping=fixture()
    for name in ('a0','a1','z0','z1'):scores['results'][name][0]['task_macro']=.4
    assert select(scores,audit,mapping)['escalation_student_policy']=='base'
    audit['arms']['h0']['protocol_clean']=False
    result=select(scores,audit,mapping)
    assert result['escalation_student_policy'] is None and not result['latent_prerequisite_observed']
    mapping['base'].reverse()
    with pytest.raises(ValueError,match='not paired'):select(scores,audit,mapping)
