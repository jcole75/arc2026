from pathlib import Path
import hashlib
import json
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from select_opencode_confirmation_candidate import choose,stage


def test_confirmation_selection_quality_then_time_then_identity():
    candidates=[{'policy_id':'teacher-7','pooled_score':.5,'mean_seconds':500},
                {'policy_id':'student-14','pooled_score':.6,'mean_seconds':800}]
    assert choose(candidates)['policy_id']=='student-14'
    candidates.append({'policy_id':'escalation-4b','pooled_score':.6,'mean_seconds':700})
    assert choose(candidates)['policy_id']=='escalation-4b'
    candidates.append({'policy_id':'a-tiebreak','pooled_score':.6,'mean_seconds':700})
    assert choose(candidates)['policy_id']=='a-tiebreak'
    assert choose([]) is None
    with pytest.raises(ValueError,match='duplicate'):choose([candidates[0],candidates[0]])
    with pytest.raises(ValueError,match='invalid'):choose([{'policy_id':'x','pooled_score':float('nan'),'mean_seconds':1}])


def test_stage_recomputes_gate_without_opening_labels(tmp_path):
    mapping={'base':['b0','b1'],'champion':['c0','c1'],'candidates':{'7':['a0','a1'],'14':['z0','z1']}}
    scores={'results':{},'arm_metadata':{},'source_sha256':{},'solutions_path':str(tmp_path/'DO_NOT_OPEN_LABELS')}
    arms={}
    for prefix,values in [('b',[.4,.4]),('c',[.5,.5]),('a',[.8,.3]),('z',[.6,.6])]:
        for replicate,value in enumerate(values):
            name=prefix+str(replicate)
            scores['results'][name]=[{'cutoff_seconds':3600,'task_macro':value}]
            scores['arm_metadata'][name]={'replicate':replicate,'observed_completion_seconds':1000}
            arms[name]={'protocol_clean':True}
    path=tmp_path/'scores.json';path.write_text(json.dumps(scores))
    audit={'status':'COMPLETE','score_file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'arms':arms}
    (tmp_path/'protocol_audit.json').write_text(json.dumps(audit));(tmp_path/'mapping.json').write_text(json.dumps(mapping))
    result,_=stage(tmp_path,'teacher')
    assert [r['policy_id'] for r in result]==['teacher-14']
    path.write_text('{}')
    with pytest.raises(ValueError,match='binding'):stage(tmp_path,'teacher')
