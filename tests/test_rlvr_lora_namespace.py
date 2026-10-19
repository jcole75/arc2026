import json
import struct

import pytest

from scripts import rlvr_serving as serving


def write_adapter(tmp_path, prefix=serving.SOURCE_PREFIX, b_value=b'\x01\x00'):
    model = tmp_path / 'model'; model.mkdir()
    (model / 'config.json').write_text(json.dumps({'architectures': ['Qwen3_5ForConditionalGeneration']}))
    adapter = tmp_path / 'adapter'; adapter.mkdir()
    header = {prefix + '0.mlp.down_proj.lora_' + part + '.weight':
              {'dtype': 'BF16', 'shape': [1, 1], 'data_offsets': [offset, offset + 2]}
              for part, offset in [('A', 0), ('B', 2)]}
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    (adapter / 'adapter_model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + b'\x80\x3f' + b_value)
    (adapter / 'adapter_config.json').write_text('{}')
    return model, adapter


def test_recognizes_text_and_conditional_namespaces(tmp_path):
    model, adapter = write_adapter(tmp_path)
    receipt = serving.adapter_namespace(model, adapter)
    assert receipt['namespace'] == 'text_model'
    assert receipt['tensor_count'] == 2 and not receipt['zero_delta']


def test_pristine_zero_delta_is_identified_from_actual_b_bytes(tmp_path):
    model, adapter = write_adapter(tmp_path, serving.SERVING_PREFIX, b'\0\0')
    receipt = serving.adapter_namespace(model, adapter)
    assert receipt['namespace'] == 'conditional_model' and receipt['zero_delta']


def test_unknown_architecture_fails_before_spawning_gpu_server(tmp_path):
    model, adapter = write_adapter(tmp_path)
    (model / 'config.json').write_text('{"architectures": ["UnverifiedArchitecture"]}')
    with pytest.raises(ValueError, match='not audited'):
        serving.start_pinned_server(tmp_path, model, model, adapter, 'base', 'policy', 4,
            lambda *args: pytest.fail('must reject before GPU launch'), model, lambda *args: None)


def test_wrong_namespace_is_rejected(tmp_path):
    model, adapter = write_adapter(tmp_path, 'base_model.model.vision_tower.')
    with pytest.raises(ValueError, match='unsupported adapter'):
        serving.adapter_namespace(model, adapter)


def test_truncated_tensor_payload_is_rejected(tmp_path):
    model, adapter = write_adapter(tmp_path)
    p = adapter / 'adapter_model.safetensors'
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match='offsets'):
        serving.adapter_namespace(model, adapter)


def response(model, value=-1.0, tokens=('a', 'b')):
    return {'model': model, 'choices': [{'logprobs': {'content': [
        {'token': token, 'top_logprobs': [{'token': 'x', 'logprob': value}]}
        for token in tokens]}}]}


@pytest.mark.parametrize('zero_delta, effect, passes', [(False, 0, False),
    (False, 0.1, True), (True, 0, True), (True, 0.1, False)])
def test_effect_gate_distinguishes_zero_initial_policy_from_ignored_trained_adapter(tmp_path, zero_delta, effect, passes):
    def request(body):
        return response(body['model'], -1 + (effect if body['model'] == 'policy' else 0))
    if passes:
        result = serving.adapter_effect_gate(tmp_path, 'probe', 'base', 'policy',
            {'zero_delta': zero_delta}, request)
        assert result['activation_demonstrated'] == (not zero_delta)
        assert result['pristine_zero_delta_distribution_verified'] == zero_delta
    else:
        with pytest.raises(ValueError, match='stored policy delta'):
            serving.adapter_effect_gate(tmp_path, 'probe', 'base', 'policy',
                {'zero_delta': zero_delta}, request)
        assert json.loads((tmp_path / 'probe.ADAPTER_EFFECT.json').read_text())['status'] == 'FAIL'


def test_base_instability_cannot_masquerade_as_adapter_activation(tmp_path):
    calls = []
    def request(body):
        calls.append(body['model'])
        return response(body['model'], -1 + len(calls) * 0.1)
    with pytest.raises(ValueError, match='stored policy delta'):
        serving.adapter_effect_gate(tmp_path, 'probe', 'base', 'policy', {'zero_delta': False}, request)


def test_effect_gate_rejects_wrong_response_route(tmp_path):
    with pytest.raises(ValueError, match='model route'):
        serving.adapter_effect_gate(tmp_path, 'probe', 'base', 'policy', {'zero_delta': False},
            lambda body: response('wrong'))
    assert json.loads((tmp_path / 'probe.ADAPTER_EFFECT.json').read_text())['status'] == 'FAIL'


def test_logits_are_compared_only_while_contexts_match():
    a = response('base', tokens=('a', 'b', 'c'))
    b = response('policy', tokens=('a', 'x', 'c'))
    b['choices'][0]['logprobs']['content'][2]['top_logprobs'][0]['logprob'] = -100
    diff = serving.logprob_difference(a, b)
    assert diff['first_token_divergence'] == 1
    assert diff['maximum_common_logprob_difference'] == 0


def test_nonfinite_probe_is_rejected():
    with pytest.raises(ValueError, match='invalid adapter-effect'):
        serving.logprob_difference(response('base'), response('policy', float('nan')))


def test_namespace_export_preserves_real_tensor_bytes_and_original_file(tmp_path):
    torch = pytest.importorskip('torch')
    safe_open = pytest.importorskip('safetensors').safe_open
    model, adapter = write_adapter(tmp_path)
    original = (adapter / 'adapter_model.safetensors').read_bytes()
    exported, receipt = serving.prepare_serving_adapter(tmp_path, 'owned', model, adapter)
    assert exported != adapter
    assert (adapter / 'adapter_model.safetensors').read_bytes() == original
    assert receipt['namespace'] == 'conditional_model'
    with safe_open(str(adapter / 'adapter_model.safetensors'), framework='pt') as a, safe_open(
            str(exported / 'adapter_model.safetensors'), framework='pt') as b:
        for key in a.keys():
            target = key.replace(serving.SOURCE_PREFIX, serving.SERVING_PREFIX, 1)
            assert torch.equal(a.get_tensor(key).view(torch.uint8), b.get_tensor(target).view(torch.uint8))


def test_export_rejects_nonfinite_weights_before_creating_serving_copy(tmp_path):
    pytest.importorskip('torch'); pytest.importorskip('safetensors')
    model, adapter = write_adapter(tmp_path, b_value=b'\xc0\x7f')
    with pytest.raises(ValueError, match='nonfinite'):
        serving.prepare_serving_adapter(tmp_path, 'owned', model, adapter)
    assert not (tmp_path / 'owned.adapter').exists()
