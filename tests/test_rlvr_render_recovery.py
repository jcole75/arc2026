import copy
import hashlib
import importlib
from io import BytesIO
import json
from pathlib import Path

import pytest


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('rlvr_policy_capture')


def test_budget_uses_completion_renderer_with_unchanged_prompt(capture,monkeypatch):
    request={'model':'accepted','messages':[{'role':'assistant','content':'',
        'reasoning_content':'retained reasoning','tool_calls':[]},{'role':'user','content':'feedback'}],
        'tools':[{'type':'function','function':{'name':'read','parameters':{'type':'object'}}}],
        'tool_choice':'auto','chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':'xhigh'},
        'stream':True,'max_tokens':32000,'max_completion_tokens':30000}
    original=copy.deepcopy(request);seen=[]
    def reply(query,**kwargs):
        seen.append((query.full_url,json.loads(query.data)))
        return BytesIO(json.dumps({'token_ids':list(range(33801))}).encode())
    monkeypatch.setattr(capture.urllib.request,'urlopen',reply)
    count,limit,sha=capture._tokenize_request(request,port=18081)
    assert count==33801 and limit==65536 and len(sha)==64
    assert seen[0][0].endswith('/v1/chat/completions/render')
    assert seen[0][1]=={**request,'max_tokens':1,'max_completion_tokens':1}
    assert request==original


@pytest.mark.parametrize('response',[{}, {'token_ids':[]},{'token_ids':[1,True]}, {'token_ids':[-1]}])
def test_missing_exact_render_tokens_fail_closed(capture,monkeypatch,response):
    monkeypatch.setattr(capture.urllib.request,'urlopen',lambda *a,**kw:BytesIO(json.dumps(response).encode()))
    with pytest.raises(ValueError,match='exact prompt'):
        capture._tokenize_request({'messages':[]},port=1)


@pytest.mark.parametrize('both_limits',[False,True])
def test_actual_render_count_caps_output_without_changing_messages(capture,monkeypatch,tmp_path,both_limits):
    from scripts.rlvr_serving import server_command,serving_profile
    serving={**serving_profile('full_support_029'),'command':server_command(name='owned',model='/m',
        tokenizer='/t',adapter='/a',base_id='base',policy_id='policy',concurrency=4,profile='full_support_029'),
        'policy_id':'policy','adapter_effect':{'status':'PASS'},
        'serving_adapter_identity':{'original_adapter_sha256':'accepted'}}
    p=tmp_path/'serving.json';p.write_text(json.dumps(serving))
    monkeypatch.setenv('ARC2_RLVR_SERVING_RECEIPT',str(p));monkeypatch.setenv('ARC2_RLVR_TRAINING_SAMPLING','full_support')
    monkeypatch.setattr(capture,'_tokenize_request',lambda request:(33801,65536,'rendered-sha'))
    request={'model':'policy','messages':[{'role':'user','content':'unchanged'}],'max_tokens':32000}
    if both_limits:request['max_completion_tokens']=32000
    raw,receipt=capture.prepare(json.dumps(request).encode(),method='POST',path='/v1/chat/completions',enabled=True)
    forwarded=json.loads(raw);key='max_completion_tokens' if both_limits else 'max_tokens'
    assert forwarded[key]==31671 and forwarded['messages']==request['messages']
    assert receipt['context_budget']['method']=='chat_completion_render_v1'
    assert receipt['context_budget']['prompt_token_ids_sha256']=='rendered-sha'
    assert key not in receipt['preserved_fields']


@pytest.mark.parametrize('wrong',['none','hash','count','window'])
def test_actual_capture_must_equal_preflight_rendered_ids(tmp_path,wrong):
    from scripts.rlvr_core import load_capture,digest
    from scripts.rlvr_sampling import LEGACY
    p=tmp_path/'0001';p.mkdir()
    (p/'request.json').write_text(json.dumps({'method':'POST','path':'/v1/chat/completions'}))
    req={**LEGACY,'model':'policy','logprobs':True,'return_token_ids':True,'return_tokens_as_token_ids':True}
    (p/'forwarded_request.body').write_text(json.dumps(req))
    event={'prompt_token_ids':[1],'choices':[{'index':0,'token_ids':[2],
        'logprobs':{'content':[{'token':'token_id:2','logprob':-.5}]},'delta':{'content':'x'},'finish_reason':'stop'}],
        'usage':{'prompt_tokens':1,'completion_tokens':1}}
    body=p/'response.body';body.write_text('data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n')
    budget={'method':'chat_completion_render_v1','prompt_tokens':1,'max_model_len':65536,
        'prompt_token_ids_sha256':hashlib.sha256(b'[1]').hexdigest()}
    if wrong=='hash':budget['prompt_token_ids_sha256']='other'
    if wrong=='count':budget['prompt_tokens']=2
    if wrong=='window':budget['max_model_len']=262144
    (p/'result.json').write_text(json.dumps({'complete':True,'upstream_status':200,'error':None,
        'response_body_sha256':digest(body),'usage_injection':{'logprobs_mode':'raw_logprobs',
        'native_rlvr_telemetry':True,'context_budget':budget}}))
    if wrong=='none':assert load_capture(tmp_path)[0]['prompt_token_ids']==[1]
    else:
        with pytest.raises(ValueError,match='renderer.*disagree'):load_capture(tmp_path)


@pytest.mark.parametrize('mutation',['none','active','wrong_step','wrong_gate','exit0'])
def test_recovery_is_only_for_stopped_diagnosed_second_update(capture,mutation):
    recovery=importlib.import_module('run_arc2_fresh_rl_recovery_20260924')
    state={'phase':'failed','completed_updates':2,'active_update':'update_002','active_gate':'updated_canary_002'}
    service={'ActiveState':'failed','ExecMainStatus':'1'}
    if mutation=='active':service['ActiveState']='active'
    if mutation=='wrong_step':state['completed_updates']=3
    if mutation=='wrong_gate':state['active_gate']='current_canary_001'
    if mutation=='exit0':service['ExecMainStatus']='0'
    if mutation=='none':recovery.require_failed_parent(state,service)
    else:
        with pytest.raises(ValueError,match='preserved, stopped'):recovery.require_failed_parent(state,service)


def test_render_replay_checks_previously_captured_ids_before_new_generation(capture,tmp_path,monkeypatch):
    recovery=importlib.import_module('run_arc2_fresh_rl_recovery_20260924')
    root=tmp_path/'work/acceptance';folder=root/'good';folder.mkdir(parents=True)
    (folder/'forwarded_request.body').write_text(json.dumps({'messages':[],'max_tokens':32000}))
    group=root/'group_003';group.mkdir()
    (group/'GROUP.json').write_text(json.dumps({'episodes':[{'requests':[{'capture':str(folder),'prompt_token_ids':[1,2]}]}]}))
    bad=root/recovery.BAD_CAPTURE;bad.mkdir(parents=True)
    (bad/'forwarded_request.body').write_text(json.dumps({'messages':[{'role':'user','content':'bad'}],'max_tokens':32000}))
    monkeypatch.setattr(recovery,'PARENT',tmp_path)
    def render(q,**kw):
        return (33801,65536,'bad-sha') if q['messages'] else (2,65536,hashlib.sha256(b'[1,2]').hexdigest())
    monkeypatch.setattr(recovery,'_tokenize_request',render)
    result=recovery.render_replay(tmp_path)
    assert result['generation_requests']==0 and len(result['requests'])==1
    assert result['failed_request_forwarded_output_tokens']==31671
    monkeypatch.setattr(recovery,'_tokenize_request',lambda *a,**kw:(2,65536,'wrong'))
    with pytest.raises(ValueError,match='previously captured'):recovery.render_replay(tmp_path)
