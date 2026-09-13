#!/usr/bin/env python3
"""Check whether DiffusionGemma's batched forward matches single-item forwards."""

import json
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from train_diffusiongemma_direct_pilot import encode_episode
from train_diffusiongemma_direct_eos_batch2 import forward_kwargs


def compare(items, model, pad, eos):
    torch.manual_seed(117)
    kwargs, _ = forward_kwargs(items, model, pad, eos)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        batched = model(**kwargs).logits.detach()
        singles = []
        for i in range(2):
            solo = {k: v[i:i + 1] for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
            solo['self_conditioning_logits'] = None
            singles.append(model(**solo).logits.detach())
    deltas = [(batched[i:i + 1].float() - singles[i].float()).abs() for i in range(2)]
    return {'lengths': [int(item[0].numel()) for item in items],
            'mean': [float(d.mean()) for d in deltas],
            'max': [float(d.max()) for d in deltas]}


def main():
    output = Path('/output')
    output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    eos = eos[0] if isinstance(eos, (tuple, list)) else eos
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        '/model', torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias='none',
        target_modules=(r'.*(?:encoder\.language_model|decoder)\..*'
                        r'(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$')))
    model.eval()
    prepared = []
    for line in Path('/data/train.jsonl').read_text().splitlines():
        sample, _ = encode_episode(json.loads(line), processor, tokenizer, eos, 256)
        if sample is not None:
            prepared.append(sample)
    prepared.sort(key=lambda item: item[0].numel())
    shortest = prepared[0]
    longest = prepared[-1]
    mid = prepared[len(prepared) // 2]
    same = next((item for item in prepared if item is not mid and
                 item[0].numel() == mid[0].numel()), None)
    near = min((item for item in prepared if item is not mid),
               key=lambda item: abs(item[0].numel() - mid[0].numel()))
    unequal = min(((prepared[i], prepared[i + 1]) for i in range(len(prepared) - 1)
                   if prepared[i][0].numel() != prepared[i + 1][0].numel()),
                  key=lambda pair: pair[1][0].numel() - pair[0][0].numel())
    counts = Counter(int(item[0].numel()) for item in prepared)
    pairs = [('short_long', [shortest, longest]),
             ('long_short', [longest, shortest]),
             ('mid_near', [mid, near]),
             ('near_mid', [near, mid]),
             ('nearest_unequal', list(unequal)),
             ('nearest_unequal_reverse', list(reversed(unequal))),
             ('same_long', [longest, longest])]
    if same is not None:
        pairs.append(('same_length', [mid, same]))
    results = [{'case': name, **compare(items, model, pad, eos)} for name, items in pairs]
    (output / 'DIAGNOSTIC.json').write_text(json.dumps({
        'schema': 'diffusiongemma-batch-padding-diagnostic-v1',
        'prepared_count': len(prepared),
        'same_length_pairable_rows': sum(2 * (n // 2) for n in counts.values()),
        'unique_prompt_lengths': len(counts),
        'results': results}, indent=2) + '\n')
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
