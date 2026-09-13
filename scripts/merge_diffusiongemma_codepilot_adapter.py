#!/usr/bin/env python3
"""Merge the short-code DiffusionGemma LoRA for vLLM, which lacks model LoRA support."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


MODEL = Path('/model')
ADAPTER = Path('/adapter')
OUT = Path('/output')


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'STARTED').exists(), 'immutable merge run ID already started'
    (OUT / 'STARTED').write_text(str(time.time()) + '\n')
    started = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    adapted = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
    before = None
    probe_suffix = None
    for name, param in adapted.named_parameters():
        if name.endswith('q_proj.base_layer.weight'):
            before = param.detach().float().cpu().clone()
            normalized = name.replace('.base_layer.weight', '.weight')
            if 'encoder.language_model' in normalized:
                probe_suffix = 'encoder.language_model' + normalized.split('encoder.language_model', 1)[1]
            elif 'decoder' in normalized:
                probe_suffix = 'decoder' + normalized.split('decoder', 1)[1]
            else:
                raise RuntimeError(f'unexpected LoRA probe name: {name}')
            print(json.dumps({'probe_parameter': name,
                              'probe_elements': int(param.numel())}), flush=True)
            break
    if before is None:
        raise RuntimeError('no text attention q_proj probe for LoRA merge')
    merged = adapted.merge_and_unload()
    max_delta = None
    for name, param in merged.named_parameters():
        if name.endswith(probe_suffix):
            max_delta = float((param.detach().float().cpu() - before).abs().max())
            break
    if max_delta is None or max_delta <= 0:
        raise RuntimeError(f'LoRA merge did not change probed weight: {max_delta}')
    print(json.dumps({'merge_probe_max_abs_delta': max_delta,
                      'elapsed_seconds': time.time() - started}), flush=True)
    merged = merged.to('cpu')
    torch.cuda.empty_cache()
    merged.save_pretrained(OUT / 'model', safe_serialization=True, max_shard_size='5GB')
    processor.save_pretrained(OUT / 'model')
    receipt = {'schema': 'diffusiongemma-codepilot-lora-merge-v1',
               'base_model': str(MODEL), 'adapter': str(ADAPTER),
               'probe_max_abs_delta': max_delta,
               'elapsed_seconds': time.time() - started,
               'dtype': 'bfloat16', 'merged_model': str(OUT / 'model')}
    (OUT / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
