"""Pinned, owned vLLM serving independent of the training Python environment."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path


IMAGE = 'sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d'
VERSION = '0.27.1'

SOURCE_PREFIX = 'base_model.model.model.layers.'
SERVING_PREFIX = 'base_model.model.model.language_model.layers.'
CONDITIONAL_ARCHITECTURES = {'Qwen3_5ForConditionalGeneration'}


def adapter_namespace(model, adapter):
    """Inspect the real safetensors header before reserving a GPU."""
    config = json.loads((Path(model) / 'config.json').read_text())
    architectures = config.get('architectures', [])
    if len(architectures) != 1 or architectures[0] not in CONDITIONAL_ARCHITECTURES:
        raise ValueError('LoRA serving namespace is not audited for this architecture')
    path = Path(adapter) / 'adapter_model.safetensors'
    with path.open('rb') as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError('truncated adapter header')
        length = struct.unpack('<Q', prefix)[0]
        if not 0 < length <= 16 * 1024 * 1024:
            raise ValueError('invalid adapter header length')
        header = json.loads(source.read(length))
        tensors = {k: v for k, v in header.items() if k != '__metadata__'}
        if not tensors:
            raise ValueError('empty adapter')
        if all(k.startswith(SOURCE_PREFIX) for k in tensors):
            namespace = 'text_model'
        elif all(k.startswith(SERVING_PREFIX) for k in tensors):
            namespace = 'conditional_model'
        else:
            raise ValueError('mixed or unsupported adapter tensor namespaces')
        a_keys = {k.removesuffix('.lora_A.weight') for k in tensors if k.endswith('.lora_A.weight')}
        b_keys = {k.removesuffix('.lora_B.weight') for k in tensors if k.endswith('.lora_B.weight')}
        if not a_keys or a_keys != b_keys or len(tensors) != 2 * len(a_keys):
            raise ValueError('adapter requires complete LoRA A/B pairs')
        payload_size = path.stat().st_size - 8 - length
        zero_delta = True
        for key, value in tensors.items():
            start, end = value['data_offsets']
            if not 0 <= start < end <= payload_size:
                raise ValueError('adapter tensor offsets are invalid')
            if key.endswith('.lora_B.weight') and zero_delta:
                source.seek(8 + length + start)
                remaining = end - start
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError('truncated adapter tensor')
                    if any(chunk):
                        zero_delta = False
                        break
                    remaining -= len(chunk)
    return {'architecture': architectures[0], 'namespace': namespace,
            'tensor_count': len(tensors), 'zero_delta': zero_delta}


def prepare_serving_adapter(folder, name, model, adapter):
    # Training keeps its own namespace and optimizer identity. Only the separate
    # read-only serving copy changes names; the exporter verifies every byte.
    if __package__:
        from .export_arc2_lora_serving_namespace import digest, export
    else:
        from export_arc2_lora_serving_namespace import digest, export
    adapter = Path(adapter)
    identity = adapter_namespace(model, adapter)
    original_sha = digest(adapter / 'adapter_model.safetensors')
    config_sha = digest(adapter / 'adapter_config.json')
    serving = adapter
    if identity['namespace'] == 'text_model':
        serving = Path(folder) / (name + '.adapter')
        export(adapter, serving, original_sha)
    exported = adapter_namespace(model, serving)
    if (exported['namespace'] != 'conditional_model'
            or exported['tensor_count'] != identity['tensor_count']
            or exported['zero_delta'] != identity['zero_delta']
            or digest(adapter / 'adapter_model.safetensors') != original_sha
            or digest(serving / 'adapter_config.json') != config_sha):
        raise ValueError('serving export identity mismatch')
    return serving, {**exported, 'original_adapter': str(adapter),
        'original_adapter_sha256': original_sha, 'adapter_config_sha256': config_sha,
        'serving_adapter': str(serving), 'serving_adapter_sha256': digest(serving / 'adapter_model.safetensors')}


def logprob_difference(base, adapted):
    first = base['choices'][0]['logprobs']['content']
    second = adapted['choices'][0]['logprobs']['content']
    if not first or not second:
        raise ValueError('missing adapter-effect log probabilities')
    maximum, changed, divergence = 0.0, False, None
    for position, (a, b) in enumerate(zip(first, second)):
        left, right = ({x['token']: x['logprob'] for x in row['top_logprobs']} for row in (a, b))
        if not left or not right or not all(math.isfinite(x) for x in [*left.values(), *right.values()]):
            raise ValueError('invalid adapter-effect log probabilities')
        common = left.keys() & right.keys()
        maximum = max(maximum, max((abs(left[t] - right[t]) for t in common), default=0))
        changed |= left.keys() != right.keys()
        if a.get('token') != b.get('token'):
            divergence = position
            break
    return {'top_token_set_changed': changed, 'maximum_common_logprob_difference': maximum,
            'first_token_divergence': divergence}


def adapter_effect_gate(folder, name, base_id, policy_id, identity, request_json=None):
    """Check observed policy activation, with an explicit pristine-zero case."""
    if request_json is None:
        def request_json(body):
            request = urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
    probes = []
    receipt_path = Path(folder) / (name + '.ADAPTER_EFFECT.json')
    receipt_path.write_text(json.dumps({'status': 'STARTED', 'adapter_identity': identity,
                                      'probes': probes}, indent=2) + '\n')
    for prompt in ('Compute 19 times 23.', 'Describe how to rotate a small integer grid clockwise.'):
        replies = {}
        for label, model_id in (('base', base_id), ('adapted', policy_id), ('base_repeat', base_id)):
            body = {'model': model_id, 'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 64, 'temperature': 0, 'seed': 2026092401,
                    'logprobs': True, 'top_logprobs': 10,
                    'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'xhigh'}}
            try:
                replies[label] = request_json(body)
                if replies[label].get('model') != model_id:
                    raise ValueError('adapter probe returned an unexpected model route')
            except Exception as error:
                receipt_path.write_text(json.dumps({'status': 'FAIL', 'error': repr(error),
                    'adapter_identity': identity, 'completed_probes': probes,
                    'current_prompt': prompt, 'responses': replies}, indent=2) + '\n')
                raise
        probes.append({'prompt': prompt, 'responses': replies,
            'difference': logprob_difference(replies['base'], replies['adapted']),
            'base_repeat': logprob_difference(replies['base'], replies['base_repeat'])})
    def changed(diff):
        return (diff['top_token_set_changed'] or diff['first_token_divergence'] is not None
                or diff['maximum_common_logprob_difference'] > 1e-6)
    stable = all(not changed(p['base_repeat']) for p in probes)
    effects = [changed(p['difference']) for p in probes]
    zero_delta = identity['zero_delta']
    passed = stable and (not any(effects) if zero_delta else any(effects))
    receipt = {'status': 'PASS' if passed else 'FAIL', 'observed_unix': time.time(),
        'purpose': 'unscored fixed-text policy-distribution acceptance; no ARC labels',
        'adapter_identity': identity, 'activation_demonstrated': passed and not zero_delta,
        'pristine_zero_delta_distribution_verified': passed and zero_delta, 'probes': probes}
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    if not passed:
        raise ValueError('served adapter effect does not match the stored policy delta')
    return {key: value for key, value in receipt.items() if key != 'probes'}


def serving_profile(profile):
    if __package__:
        from .rlvr_sampling import SELECTED, LEGACY
    else:
        from rlvr_sampling import SELECTED, LEGACY
    if profile == 'legacy_027':
        return {'image': IMAGE, 'vllm_version': VERSION, 'tool_parser': 'qwen3_coder',
                'logprobs_mode': 'raw_logprobs', 'sampling': LEGACY}
    if profile in ('selected_029', 'full_support_029'):
        return {'image': 'sha256:785fd756b4ae1cacda7612cb859dbf227330e8ced9a6fdea42e9379128bebce0',
                'vllm_version': '0.29.0', 'tool_parser': 'qwen3_xml',
                'logprobs_mode': 'processed_logprobs' if profile == 'selected_029' else 'raw_logprobs',
                'sampling': SELECTED if profile == 'selected_029' else LEGACY}
    raise ValueError('unknown frozen serving profile')


def server_command(*, name, model, tokenizer, adapter, base_id, policy_id, concurrency,
                   profile='legacy_027'):
    if concurrency < 1:
        raise ValueError('positive serving concurrency required')
    config = serving_profile(profile)
    command = [
        'sudo', 'docker', 'run', '--rm', '--name', name, '--gpus', 'all',
        '--ipc=host', '--network', 'host', '--label', 'arc2.rlvr.owner=' + name,
        '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1',
        '-v', '/var/cache/arc-qwen38-vllm:/root/.cache/vllm',
        '-v', str(model) + ':/models/base:ro',
        '-v', str(tokenizer) + ':/models/tokenizer:ro',
        '-v', str(adapter) + ':/models/adapter:ro',
        config['image'], '--model', '/models/base', '--tokenizer', '/models/tokenizer',
        '--host', '127.0.0.1', '--port', '18081', '--dtype', 'bfloat16',
        '--served-model-name', base_id, '--max-model-len', '65536',
        '--max-num-seqs', str(concurrency), '--max-num-batched-tokens', '8192',
        '--gpu-memory-utilization', '0.85', '--enable-prefix-caching',
        '--enable-lora', '--max-lora-rank', '32', '--max-loras', '1',
        '--lora-modules', policy_id + '=/models/adapter',
        '--enable-auto-tool-choice', '--tool-call-parser', config['tool_parser'],
        '--reasoning-parser', 'qwen3', '--generation-config', 'vllm',
        '--language-model-only', '--limit-mm-per-prompt', '{"image":0,"video":0}',
        '--default-chat-template-kwargs', '{"enable_thinking":true}',
    ]
    if profile in ('selected_029', 'full_support_029'):
        command += ['--logprobs-mode', config['logprobs_mode']]
        # BF16 replay acceptance is deliberate and separate from the NVFP4/MTP
        # evaluation backend. No speculative decoding during exact RL capture.
        command[command.index('--default-chat-template-kwargs') + 1] = '{"enable_thinking":true,"reasoning_effort":"xhigh"}'
    return command


class OwnedServer:
    def __init__(self, process, name):
        self.process, self.name = process, name

    def poll(self):
        return self.process.poll()

    @property
    def returncode(self):
        return self.process.returncode

    def stop_server(self):
        # Stopping only the docker client can orphan the CUDA process. Stop the
        # uniquely named and labelled container before returning to the trainer.
        result = subprocess.run(['sudo', 'docker', 'inspect', self.name],
                                capture_output=True, text=True, timeout=20)
        if result.returncode == 0:
            info = json.loads(result.stdout)[0]
            if info['Config'].get('Labels', {}).get('arc2.rlvr.owner') != self.name:
                raise RuntimeError('container ownership receipt mismatch')
            subprocess.run(['sudo', 'docker', 'stop', '--time', '20', self.name],
                           capture_output=True, check=True, timeout=40)
        self.process.wait(timeout=30)


def start_pinned_server(folder: Path, model, tokenizer, adapter, base_id, policy_id,
                        concurrency, spawn, source, wait_ready, profile='legacy_027'):
    name = 'arc2-rlvr-' + uuid.uuid4().hex[:16]
    serving_adapter, adapter_identity = prepare_serving_adapter(folder, name, model, adapter)
    command = server_command(name=name, model=model, tokenizer=tokenizer, adapter=serving_adapter,
                             base_id=base_id, policy_id=policy_id, concurrency=concurrency, profile=profile)
    owned = OwnedServer(spawn(command, folder, name, source), name)
    try:
        wait_ready(owned, 18081, timeout=900)
        effect = adapter_effect_gate(folder, name, base_id, policy_id, adapter_identity)
        if __package__:
            from .export_arc2_lora_serving_namespace import digest
        else:
            from export_arc2_lora_serving_namespace import digest
        if (digest(Path(adapter) / 'adapter_model.safetensors') != adapter_identity['original_adapter_sha256']
                or digest(serving_adapter / 'adapter_model.safetensors') != adapter_identity['serving_adapter_sha256']
                or digest(Path(adapter) / 'adapter_config.json') != adapter_identity['adapter_config_sha256']
                or digest(serving_adapter / 'adapter_config.json') != adapter_identity['adapter_config_sha256']):
            raise ValueError('adapter identity changed during serving acceptance')
        receipt = {**serving_profile(profile), 'profile': profile, 'container': name,
                   'model': str(model), 'tokenizer': str(tokenizer), 'adapter': str(adapter),
                   'serving_adapter_identity': adapter_identity, 'adapter_effect': effect,
                   'base_id': base_id, 'policy_id': policy_id, 'concurrency': concurrency,
                   'ready_unix': time.time(), 'command': command}
        (folder / (name + '.SERVING.json')).write_text(json.dumps(receipt, indent=2) + '\n')
        owned.receipt_path = folder / (name + '.SERVING.json')
    except BaseException:
        owned.stop_server()
        raise
    return owned
