#!/usr/bin/env python3
"""Export a text-model LoRA for Qwen3_5ForConditionalGeneration without changing tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def export(original, output, expected_sha):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = original/'adapter_model.safetensors'
    if digest(weights) != expected_sha:
        raise ValueError('source adapter identity differs from the requested checkpoint')
    old, new = 'base_model.model.model.layers.', 'base_model.model.model.language_model.layers.'
    tensors, mapping = {}, []
    with safe_open(weights, framework='pt', device='cpu') as source:
        for key in source.keys():
            if not key.startswith(old):
                raise ValueError('unexpected source namespace: '+key)
            target = new+key[len(old):]
            if target in tensors:
                raise ValueError('duplicate exported tensor name')
            tensor = source.get_tensor(key)
            if not torch.isfinite(tensor).all():
                raise ValueError('nonfinite source adapter tensor: '+key)
            tensors[target] = tensor
            mapping.append((key, target))
    if not mapping:
        raise ValueError('empty adapter')
    output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, str(output/'adapter_model.safetensors'))
    shutil.copy2(original/'adapter_config.json', output/'adapter_config.json')
    with safe_open(weights, framework='pt', device='cpu') as source, safe_open(
            output/'adapter_model.safetensors', framework='pt', device='cpu') as target:
        if len(source.keys()) != len(target.keys()) or len(source.keys()) != len(mapping):
            raise ValueError('tensor count changed during export')
        for old_key, new_key in mapping:
            a, b = source.get_tensor(old_key), target.get_tensor(new_key)
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError('tensor values changed during namespace export: '+old_key)
    receipt = {'status': 'VERIFIED', 'created_unix': time.time(),
        'purpose': 'Serving namespace compatibility only; no tensor-value changes or optimizer update',
        'original_adapter': str(original), 'original_adapter_sha256': expected_sha,
        'adapter_sha256': digest(output/'adapter_model.safetensors'),
        'adapter_config_sha256': digest(output/'adapter_config.json'),
        'tensor_count': len(mapping), 'tensor_values_bitwise_equal': True,
        'rename': {'from_prefix': old, 'to_prefix': new},
        'model_architecture': 'Qwen3_5ForConditionalGeneration',
        'vllm_model_prefix': 'language_model.model.layers.', 'tensor_mapping': mapping}
    (output/'EXPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return {key: value for key, value in receipt.items() if key != 'tensor_mapping'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.adapter, args.output, args.expected_sha256), indent=2))
