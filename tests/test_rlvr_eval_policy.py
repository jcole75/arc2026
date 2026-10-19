import json
from pathlib import Path
import pytest
from scripts.rlvr_eval_policy import evaluation_command, audit_evaluation_records, validate_evaluation_source


def test_evaluation_has_independent_explicit_policy():
    cmd = evaluation_command(Path('/run'), Path('/source'), Path('/entry'), Path('/python'),
                             port=1234, seconds=300)
    assert '--no-write-rescue-disable-thinking' not in cmd
    assert '--rescue-capture-first-candidate' in cmd
    assert cmd[cmd.index('--rlm-compaction-policy') + 1] == 'default'
    assert '--no-task-timeout' not in cmd
    assert cmd[cmd.index('--task-budget-seconds') + 1] == '300'
    assert '--rlm-inline-training-prompt' not in cmd


def test_failed_worker_cannot_pass_as_completed_evaluation():
    panel = {'a': {'test': [{}]}}
    with pytest.raises(ValueError, match='worker failures'):
        audit_evaluation_records(panel, [{'task_id': 'a', 'test_index': 0,
                                'error': 'fallback worker failed: invalid task budget'}])
    receipt = audit_evaluation_records(panel, [{'task_id': 'a', 'test_index': 0,
                               'execution_status': 'not_started_deadline_exhausted'}])
    assert receipt['coverage']['model_attempted_outputs'] == 0
    assert receipt['coverage']['deadline_skipped_outputs'] == 1


def test_source_gate_rejects_prompt_drift(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path/'scripts').mkdir()
    for name in ('eval_opencode_precommit_reconcile_arc2.py', 'run_nvarc_opencode_fallback.py'):
        text = (root/'scripts'/name).read_text()
        if name.startswith('eval_'):
            text += '\n# Work under a small time budget. Form one concrete rule quickly\n'
        (tmp_path/'scripts'/name).write_text(text)
    with pytest.raises(ValueError, match='quick-conclusion'):
        validate_evaluation_source(tmp_path)


def test_gate_accepts_the_fixed_source():
    validate_evaluation_source(Path(__file__).resolve().parents[1])


def test_capture_explicit_defaults_preserve_original_and_reject_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import rlvr_eval_capture
    original = {'model': 'model', 'messages': [{'role': 'user', 'content': 'solve'}],
                'tools': [{'type': 'function'}], 'stream': True}
    body = json.dumps(original).encode()
    forwarded, receipt = rlvr_eval_capture.prepare(body, method='POST', path='/v1/chat/completions', enabled=True)
    actual = json.loads(forwarded)
    assert json.loads(body) == original
    assert actual['messages'] == original['messages'] and actual['tools'] == original['tools']
    assert actual['chat_template_kwargs'] == {'enable_thinking': True, 'reasoning_effort': 'xhigh'}
    assert actual['temperature'] == 1 and actual['top_k'] == 20
    with pytest.raises(ValueError, match='sampling conflicts'):
        rlvr_eval_capture.prepare(json.dumps({**original, 'temperature': 0.2}).encode(),
                                 method='POST', path='/v1/chat/completions', enabled=True)


def test_pinned_environment_date_survives_midnight_without_changing_task_or_instructions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import rlvr_eval_capture
    monkeypatch.setenv('ARC2_EVAL_SYSTEM_DATE', '2026-09-23')
    forwarded_systems = []
    for actual_date in ('Wed Sep 23 2026', 'Thu Sep 24 2026'):
        system = f"Keep every instruction.\n<env>\n  Platform: linux\n  Today's date: {actual_date}\n</env>\nContract follows."
        task = "Today's date: Thu Sep 24 2026\nHere are the task's complete boards."
        original = {'model':'base','messages':[{'role':'system','content':system},
                    {'role':'user','content':task}], 'tools':[{'type':'function'}]}
        raw = json.dumps(original).encode()
        forwarded, receipt = rlvr_eval_capture.prepare(raw, method='POST', path='/v1/chat/completions', enabled=True)
        body = json.loads(forwarded)
        assert json.loads(raw) == original
        assert body['messages'][1]['content'] == task
        assert body['tools'] == original['tools']
        assert body['messages'][0]['content'] == system.replace(actual_date, 'Wed Sep 23 2026')
        assert receipt['system_prompt_date']['original_date_lines'] == ["  Today's date: "+actual_date]
        assert receipt['system_prompt_date']['fixed_iso_date'] == '2026-09-23'
        forwarded_systems.append(body['messages'][0]['content'])
    assert forwarded_systems[0] == forwarded_systems[1]


@pytest.mark.parametrize('system', [
    'Unknown solver system',
    "<env>\n  Today's date: unrecognized date\n</env>",
    "<env>\n  Today's date: Wed Sep 23 2026\n  Today's date: Thu Sep 24 2026\n</env>",
])
def test_date_pin_fails_closed_on_unknown_solver_environment(monkeypatch, system):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import rlvr_eval_capture
    monkeypatch.setenv('ARC2_EVAL_SYSTEM_DATE', '2026-09-23')
    raw = json.dumps({'messages':[{'role':'system','content':system}], 'tools':[{}]}).encode()
    with pytest.raises(ValueError, match='environment date'):
        rlvr_eval_capture.prepare(raw, method='POST', path='/v1/chat/completions', enabled=True)


def test_date_pin_preserves_compaction_without_environment_and_rejects_bad_pin(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import rlvr_eval_capture
    monkeypatch.setenv('ARC2_EVAL_SYSTEM_DATE', '2026-09-23')
    original = {'messages':[{'role':'system','content':'Summarize the session without adding instructions.'}]}
    raw = json.dumps(original).encode()
    forwarded, receipt = rlvr_eval_capture.prepare(raw, method='POST', path='/v1/chat/completions', enabled=True)
    assert json.loads(forwarded)['messages'] == original['messages']
    assert receipt['system_prompt_date']['applied'] is False
    monkeypatch.setenv('ARC2_EVAL_SYSTEM_DATE', '2026-09-31')
    with pytest.raises(ValueError):
        rlvr_eval_capture.prepare(raw, method='POST', path='/v1/chat/completions', enabled=True)


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_arc2_model_comparison_20260923
    return run_arc2_model_comparison_20260923


def test_checkpoint_cannot_be_attached_to_thinkingcap(comparison, tmp_path):
    with pytest.raises(ValueError, match='original base'):
        comparison.server_command('owned', comparison.CANDIDATE, tmp_path)
    command = comparison.server_command('owned', comparison.BASE, tmp_path)
    assert str(tmp_path)+':/models/checkpoint74:ro' in command[:command.index(comparison.IMAGE)]
    assert command[command.index('--lora-modules')+1] == 'checkpoint74=/models/checkpoint74'
    assert '--enable-lora' in command
    assert '--enable-lora' not in comparison.server_command('owned', comparison.CANDIDATE)


def test_wrong_or_mixed_route_cannot_pass_checkpoint_acceptance(comparison):
    comparison.require_model_route({'model_ids': ['checkpoint74']}, 'checkpoint74')
    for actual in ([], ['qwen38-nvfp4'], ['checkpoint74', 'qwen38-nvfp4']):
        with pytest.raises(ValueError, match='routed'):
            comparison.require_model_route({'model_ids': actual}, 'checkpoint74')


def test_checkpoint_identity_rejects_optimizer_mutation(comparison, tmp_path, monkeypatch):
    adapter = tmp_path/'policy_adapter'; adapter.mkdir()
    (adapter/'adapter_model.safetensors').write_bytes(b'preserved adapter')
    (adapter/'adapter_config.json').write_text('{}')
    (tmp_path/'optimizer.pt').write_bytes(b'preserved optimizer')
    monkeypatch.setattr(comparison, 'ADAPTER_SHA', comparison.digest(adapter/'adapter_model.safetensors'))
    monkeypatch.setattr(comparison, 'ADAPTER_CONFIG_SHA', comparison.digest(adapter/'adapter_config.json'))
    (tmp_path/'RESULT.json').write_text(json.dumps({'status': 'PASS', 'optimizer_updates': 74,
        'optimizer_state_preserved': True, 'adapter_sha256': comparison.ADAPTER_SHA,
        'optimizer_sha256': comparison.digest(tmp_path/'optimizer.pt')}))
    assert comparison.checkpoint_identity(tmp_path)['adapter_sha256'] == comparison.ADAPTER_SHA
    (tmp_path/'optimizer.pt').write_bytes(b'mutated')
    with pytest.raises(ValueError, match='identity gate'):
        comparison.checkpoint_identity(tmp_path)


def test_adapter_effect_detects_same_and_changed_logits(comparison):
    def reply(value):
        return {'choices': [{'logprobs': {'content': [{'top_logprobs': [{'token': 'a', 'logprob': value}]}]}}]}
    assert comparison.logprob_difference(reply(-1), reply(-1))['maximum_common_logprob_difference'] == 0
    assert comparison.logprob_difference(reply(-1), reply(-0.5))['maximum_common_logprob_difference'] == 0.5
    with pytest.raises(ValueError, match='invalid'):
        comparison.logprob_difference(reply(-1), reply(float('nan')))


def test_adapter_effect_checks_later_tokens_only_on_shared_context(comparison):
    def reply(rows):
        return {'choices': [{'logprobs': {'content': [
            {'token': token, 'top_logprobs': [{'token': 'a', 'logprob': value}]}
            for token, value in rows]}}]}
    observed = comparison.logprob_difference(reply([('We', -1), ('a', -1), ('a', -10)]),
                                            reply([('We', -1), ('b', -0.8), ('a', 0)]))
    assert observed['shared_context_positions_compared'] == 2
    assert observed['first_token_divergence'] == 1
    assert observed['maximum_common_logprob_difference'] == pytest.approx(0.2)


def test_serving_export_requires_pinned_values_and_bijective_namespace(comparison, tmp_path):
    (tmp_path/'adapter_model.safetensors').write_bytes(b'verified exported tensors')
    (tmp_path/'adapter_config.json').write_text('{}')
    sha = comparison.digest(tmp_path/'adapter_model.safetensors')
    checkpoint = {'adapter_sha256': 'original',
                  'adapter_config_sha256': comparison.digest(tmp_path/'adapter_config.json')}
    mapping = [[f'base_model.model.model.layers.{i}.lora_A.weight',
                f'base_model.model.model.language_model.layers.{i}.lora_A.weight'] for i in range(992)]
    receipt = {'status': 'VERIFIED', 'tensor_values_bitwise_equal': True,
        'original_adapter_sha256': 'original', 'adapter_sha256': sha,
        'tensor_count': 992, 'tensor_mapping': mapping}
    path = tmp_path/'EXPORT_RECEIPT.json';path.write_text(json.dumps(receipt))
    assert comparison.serving_adapter_identity(tmp_path, sha, checkpoint)['tensor_count'] == 992
    receipt['tensor_mapping'][0][1] = receipt['tensor_mapping'][0][0]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='namespace/value'):
        comparison.serving_adapter_identity(tmp_path, sha, checkpoint)
