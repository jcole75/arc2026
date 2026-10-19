import importlib
import json
import math
from pathlib import Path

import pytest
import torch

from scripts.rlvr_sampling import SELECTED, LEGACY, capture_sampling, sampled_logprobs
from scripts.rlvr_serving import server_command, serving_profile
from scripts.rlvr_core import load_capture, digest, controlled_stage_stops
from scripts.rlvr_integrity import require_episode_isolation


CONTRACT = {'parameters': SELECTED, 'logprobs_mode': 'processed_logprobs'}


def test_filtered_action_likelihood_and_gradients_use_selected_distribution():
    logits = torch.tensor([[math.log(.96), math.log(.04)]], requires_grad=True)
    value = sampled_logprobs(logits, torch.tensor([0]), CONTRACT)
    assert value.item() == pytest.approx(0)
    value.sum().backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
    # The frozen reference still has its full probability mass.
    assert sampled_logprobs(logits, torch.tensor([1]), CONTRACT, reference=True).item() == pytest.approx(math.log(.04))
    with pytest.raises(ValueError, match='outside.*support'):
        sampled_logprobs(logits, torch.tensor([1]), CONTRACT)


def test_top_k_is_applied_before_nucleus_and_preserves_boundary_ties():
    logits = torch.zeros(1, 25)
    # All logits tie at the kth boundary. The ascending tail removes one
    # token at p=.95, leaving 24 equal-probability supported tokens.
    outcomes = []
    for token in range(25):
        try:
            outcomes.append(sampled_logprobs(logits, torch.tensor([token]), CONTRACT).item())
        except ValueError:
            pass
    assert len(outcomes) == 24
    assert sum(math.exp(p) for p in outcomes) == pytest.approx(1, abs=1e-6)


def test_retained_action_has_normalized_gradient_and_dropped_action_has_none():
    logits = torch.tensor([[0., -1., -10.]], requires_grad=True)
    sampled_logprobs(logits, torch.tensor([0]), CONTRACT).backward()
    assert logits.grad[0, 2].item() == 0
    assert logits.grad.sum().item() == pytest.approx(0, abs=1e-6)
    assert logits.grad[0, 0].item() == pytest.approx(1 - 1/(1 + math.exp(-1)), abs=1e-6)


def test_selected_sampling_refuses_raw_logprobs_or_missing_telemetry():
    request = {**SELECTED, 'logprobs':True, 'return_token_ids':True, 'return_tokens_as_token_ids':True}
    for mode in (None, 'raw_logprobs'):
        with pytest.raises(ValueError, match='logprob mode'):
            capture_sampling(request, {'logprobs_mode':mode})
    assert capture_sampling(request, {'logprobs_mode':'processed_logprobs'})['parameters'] == SELECTED
    request['return_token_ids'] = False
    with pytest.raises(ValueError, match='telemetry'):
        capture_sampling(request, {'logprobs_mode':'processed_logprobs'})


def test_legacy_unfiltered_replay_remains_exact():
    values = torch.tensor([[0., 1., 2.]])
    actual = sampled_logprobs(values, torch.tensor([1]))
    assert actual.item() == pytest.approx(values.log_softmax(-1)[0,1].item())
    request = {**LEGACY,'logprobs':True,'return_token_ids':True,'return_tokens_as_token_ids':True}
    assert capture_sampling(request, {'native_rlvr_telemetry':True})['logprobs_mode'] == 'raw_logprobs'


def test_full_support_training_is_explicit_and_keeps_finite_low_probability_gradients():
    from scripts.rlvr_sampling import training_sampling_profile
    from scripts.rlvr_eval_policy import POLICY
    profile = training_sampling_profile('full_support')
    assert profile['parameters'] == LEGACY and POLICY['sampling'] == SELECTED
    logits = torch.tensor([[math.log(.96), math.log(.04)]], requires_grad=True)
    contract = {'parameters':profile['parameters'],'logprobs_mode':profile['logprobs_mode']}
    logp = sampled_logprobs(logits,torch.tensor([1]),contract)
    assert logp.item() == pytest.approx(math.log(.04))
    logp.backward()
    assert logits.grad.tolist()[0] == pytest.approx([-.96,.96])
    with pytest.raises(ValueError):training_sampling_profile('silent_override')


def test_full_support_native_capture_requires_matching_explicit_server(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module=importlib.import_module('rlvr_policy_capture')
    command=server_command(name='own',model='/bf16',tokenizer='/tok',adapter='/adapter',
        base_id='base',policy_id='policy',concurrency=4,profile='full_support_029')
    serving={**serving_profile('full_support_029'),'command':command,'policy_id':'policy',
        'adapter_effect':{'status':'PASS'},'serving_adapter_identity':{'original_adapter_sha256':'abc'}}
    path=tmp_path/'SERVING.json';path.write_text(json.dumps(serving))
    monkeypatch.setenv('ARC2_RLVR_SERVING_RECEIPT',str(path))
    monkeypatch.setenv('ARC2_RLVR_TRAINING_SAMPLING','full_support')
    monkeypatch.setattr(module,'_tokenize_request',lambda request:(100,65536,'prompt-sha'))
    request={'model':'policy','messages':[{'role':'user','content':'unchanged prompt'}],'max_tokens':32768}
    raw,receipt=module.prepare(json.dumps(request).encode(),method='POST',path='/v1/chat/completions',enabled=True)
    forwarded=json.loads(raw)
    assert {k:forwarded[k] for k in LEGACY}==LEGACY
    assert forwarded['messages']==request['messages']
    assert receipt['training_sampling_profile']=='full_support'
    assert receipt['sampling_contract']['logprobs_mode']=='raw_logprobs'
    assert command[command.index('--tool-call-parser')+1]=='qwen3_xml'
    assert command[command.index('--logprobs-mode')+1]=='raw_logprobs'
    monkeypatch.setenv('ARC2_RLVR_TRAINING_SAMPLING','selected')
    with pytest.raises(ValueError,match='declared sampling'):
        module.prepare(json.dumps(request).encode(),method='POST',path='/v1/chat/completions',enabled=True)


def test_selected_server_explicitly_binds_processed_mode_and_parser():
    command = server_command(name='owned',model='/bf16',tokenizer='/tokenizer',adapter='/adapter',
        base_id='base',policy_id='policy',concurrency=4,profile='selected_029')
    assert serving_profile('selected_029')['image'] in command
    assert command[command.index('--logprobs-mode')+1] == 'processed_logprobs'
    assert command[command.index('--tool-call-parser')+1] == 'qwen3_xml'
    assert command[command.index('--max-model-len')+1] == '65536'
    assert '--speculative-config' not in command
    assert json.loads(command[command.index('--default-chat-template-kwargs')+1])['reasoning_effort'] == 'xhigh'
    with pytest.raises(ValueError, match='profile'):
        serving_profile('unverified')


def test_new_capture_preserves_selected_sampling_and_checks_accepted_route(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    module = importlib.import_module('rlvr_policy_capture')
    command = server_command(name='owned',model='/bf16',tokenizer='/tokenizer',adapter='/adapter',
        base_id='base',policy_id='policy',concurrency=4,profile='selected_029')
    serving = {**serving_profile('selected_029'),'command':command,'policy_id':'policy',
        'adapter_effect':{'status':'PASS'},'serving_adapter_identity':{'original_adapter_sha256':'abc'}}
    path = tmp_path/'SERVING.json'; path.write_text(json.dumps(serving))
    monkeypatch.setenv('ARC2_RLVR_SERVING_RECEIPT',str(path))
    monkeypatch.setenv('ARC2_RLVR_TRAINING_SAMPLING','selected')
    monkeypatch.setattr(module,'_tokenize_request',lambda request:(40000,65536,'prompt-sha'))
    request = {'model':'policy','messages':[{'role':'user','content':'source only'}],
               'stream':True,'max_tokens':32768}
    forwarded, receipt = module.prepare(json.dumps(request).encode(),method='POST',
                                        path='/v1/chat/completions',enabled=True)
    actual = json.loads(forwarded)
    assert {k:actual[k] for k in SELECTED} == SELECTED
    assert actual['max_tokens'] == 25472 and actual['logprobs'] is True
    assert actual['chat_template_kwargs'] == {'enable_thinking':True,'reasoning_effort':'xhigh'}
    assert actual['messages'] == request['messages']
    assert receipt['sampling_contract']['logprobs_mode'] == 'processed_logprobs'
    for changes, error in [({'model':'base'},'route'),({'top_p':1},'sampling'),
                           ({'min_tokens':4},'forced'),({'use_beam_search':True},'forced')]:
        with pytest.raises(ValueError, match=error):
            module.prepare(json.dumps({**request,**changes}).encode(),method='POST',
                           path='/v1/chat/completions',enabled=True)
    serving['adapter_effect']['status'] = 'FAIL'; path.write_text(json.dumps(serving))
    with pytest.raises(ValueError, match='accepted'):
        module.prepare(json.dumps(request).encode(),method='POST',path='/v1/chat/completions',enabled=True)


def test_exact_capture_loader_binds_filtered_logprob_semantics(tmp_path):
    directory = tmp_path/'0001'; directory.mkdir()
    (directory/'request.json').write_text(json.dumps({'method':'POST','path':'/v1/chat/completions'}))
    request = {**SELECTED,'model':'policy','logprobs':True,'return_token_ids':True,'return_tokens_as_token_ids':True}
    (directory/'forwarded_request.body').write_text(json.dumps(request))
    event = {'prompt_token_ids':[1], 'choices':[{'index':0,'token_ids':[2],
        'logprobs':{'content':[{'token':'token_id:2','logprob':-0.5}]},
        'delta':{'content':'x'},'finish_reason':'stop'}],
        'usage':{'prompt_tokens':1,'completion_tokens':1}}
    body = directory/'response.body'; body.write_text('data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n')
    result = {'complete':True,'upstream_status':200,'error':None,
              'response_body_sha256':digest(body),'usage_injection':{'logprobs_mode':'processed_logprobs'}}
    (directory/'result.json').write_text(json.dumps(result))
    assert load_capture(tmp_path)[0]['sampling']['parameters'] == SELECTED
    result['usage_injection']['logprobs_mode'] = 'raw_logprobs'
    (directory/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='logprob mode'):
        load_capture(tmp_path)


def test_second_phase_interruptions_and_isolation_are_not_omitted(tmp_path):
    scratch = tmp_path/'scratch'; scratch.mkdir()
    event = scratch/'phase2.events'; event.write_text('host stopped at deadline\n')
    safe = {'protocol_clean':True,'filesystem_sandboxed':True,'sandbox_network_mode':'isolated',
            'workspace_preflight':{'label_free_test_projection':True,'test_solution_keys_present':False}}
    second = {'task_id':'a','test_index':0,'audit':safe,'stages':[{'name':'primary',
        'model_result':{'backend':'opencode','timed_out':True,'event_log':str(event)}}]}
    record = {'task_id':'a','test_index':0,'audit':safe,'second_answer':{'attempted':True},
              'second_answer_record':second,'stages':[]}
    path = tmp_path/'records.json'; path.write_text(json.dumps({'records':[record]}))
    assert controlled_stage_stops(path)[0]['event_sha256'] == digest(event)
    require_episode_isolation([record])
    second['audit'] = {}
    with pytest.raises(ValueError, match='isolation'):
        require_episode_isolation([record])
    second['task_id'] = 'foreign'; path.write_text(json.dumps({'records':[record]}))
    with pytest.raises(ValueError, match='foreign'):
        controlled_stage_stops(path)
