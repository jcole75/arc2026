import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from opencode_text_handoff import build_handoff, load_handoff


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    tasks={'sample':{'train':[{'input':[[1]],'output':[[1]]}],'test':[{'input':[[2]]}]}}
    program='def transform(grid): return [row[:] for row in grid]'
    directory=root/'sample/step-0'
    write(root/'run.json',{'global_started_unix':1000,'global_budget_seconds':900})
    write(root/'COMPLETE.json',{'status':'TEACHER_GENERATION_FROZEN_NO_QUERY_EXECUTION',
          'query_inputs_executed':False,'completed_unix':1101})
    write(root/'GENERATION_FROZEN.json',{'unix':1100,'candidate_records':{'sample':[
        {'step':0,'full_training_pass':True,'observed_unix':1090,'program_sha256':hashlib.sha256(program.encode()).hexdigest()}]}})
    write(directory/'request.body',{'messages':[{}, {'content':json.dumps({'demonstrations':tasks['sample']['train'],
          'previous_program':'','training_feedback':{}})}]})
    write(directory/'verifier.json',{'full_pass':True,'input_mutations':0,'errors':[],
          'training_only':True,'test_inputs_executed':False,'total_pairs':1})
    write(directory/'response.body',{'choices':[{'finish_reason':'stop','message':{'content':json.dumps({
          'rule':'Copy every cell.','evidence':'All demonstration cells match.','rejected_alternative':'None.',
          'repair_reason':'First proposal.','program':program})}}]})
    return tasks


def test_handoff_only_text_and_source_bound(tmp_path):
    tasks=fixture(tmp_path/'teacher')
    value=build_handoff(tmp_path/'teacher',tasks,1000)
    path=tmp_path/'handoff.json';write(path,value)
    assert set(load_handoff(path,tasks,1000)['sample'])=={'rule','evidence'}
    assert 'def transform' not in json.dumps(value)
    value['entries']['sample']['rule']='Unverified replacement'
    write(path,value)
    with pytest.raises(ValueError,match='differs from verified'):
        load_handoff(path,tasks,1000)


@pytest.mark.parametrize('field,value',[('input_mutations',1),('test_inputs_executed',True),('full_pass',False)])
def test_teacher_verification_required(tmp_path,field,value):
    tasks=fixture(tmp_path)
    path=tmp_path/'sample/step-0/verifier.json'
    verifier=json.loads(path.read_text());verifier[field]=value;write(path,verifier)
    with pytest.raises(ValueError,match='strictly demonstration verified'):
        build_handoff(tmp_path,tasks,1000)


def test_teacher_budget_cannot_be_reset(tmp_path):
    tasks=fixture(tmp_path)
    with pytest.raises(ValueError,match='shared budget'):
        build_handoff(tmp_path,tasks,1050)
    path=tmp_path/'COMPLETE.json';value=json.loads(path.read_text());value['completed_unix']=1901;write(path,value)
    with pytest.raises(ValueError,match='shared budget'):
        build_handoff(tmp_path,tasks,1000)
