#!/usr/bin/env python3
"""Read-only denoising loss diagnostic on previously trained direct-grid rows."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from train_diffusiongemma_direct_pilot import encode_episode


MODEL = Path('/model')
ADAPTER = Path('/adapter')
TRAIN = Path('/data/train.jsonl')
PROMPTS = Path('/data/PROMPTS.json')
PLAN = Path('/data/PLAN.json')
OUT = Path('/output')
CANVAS = 256


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def main() -> None:
    preflight_only = os.environ.get('LOSSDIAG_PREFLIGHT_ONLY') == '1'
    if (OUT / 'STARTED').exists():
        raise RuntimeError('immutable diagnostic has already started')
    plan = json.loads(PLAN.read_text())
    assert plan['schema'] == 'diffusiongemma-direct-exact2-content-loss-v1'
    assert plan['run_id'] == 'opencode_diffusiongemma_direct_eos_exact2_lossdiag15_20260913'
    assert sha(TRAIN) == plan['train_sha256']
    assert sha(PROMPTS) == plan['prompts_sha256']
    assert sha(MODEL / 'config.json') == plan['model_config_sha256']
    if not preflight_only:
        assert sha(ADAPTER / 'adapter_model.safetensors') == plan['adapter_sha256']
    assert plan['corruption_levels'] == [0.25, 0.5, 0.75, 1.0]
    assert plan['batch_size'] == 1 and plan['item_count'] == 15
    prompts = json.loads(PROMPTS.read_text())
    assert len(prompts) == 15
    names = {item['puzzle_name']: item for item in prompts}
    assert len(names) == 15
    rows = {}
    for line in TRAIN.read_text().splitlines():
        row = json.loads(line)
        if row['puzzle_name'] in names:
            if row['puzzle_name'] in rows:
                raise ValueError('duplicate selected training episode')
            rows[row['puzzle_name']] = row
    assert set(rows) == set(names)

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tokenizer = processor.tokenizer
    eos = tokenizer.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    prepared = []
    for item in prompts:
        row = rows[item['puzzle_name']]
        assert row['source_id'] == item['source_id']
        encoded, reason = encode_episode(row, processor, tokenizer, eos, CANVAS)
        assert reason is None and encoded is not None
        ids, target, _, _ = encoded
        prompt_ids = processor.apply_chat_template(
            item['messages'], tokenize=True, add_generation_prompt=True,
            return_tensors='pt')[0]
        assert torch.equal(ids.cpu(), prompt_ids.cpu()), item['item_id']
        assert len(target) >= 2 and target[-1] == eos
        prepared.append((item['item_id'], ids, target))
    if preflight_only:
        print(json.dumps({'preflight': 'passed', 'training_episode_count': len(prepared),
                          'prompt_ids_match_frozen_inputs': True,
                          'target_lengths': [len(target) for _, _, target in prepared]}))
        return

    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    vocab = int(base.config.text_config.vocab_size)
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
    model.eval()
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')
    atomic_json(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'batch_size': 1,
        'corruption_levels': plan['corruption_levels'],
        'training_episodes_only': True, 'arc_evaluation_score': False,
        'query_labels_available': False,
    })
    observations = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for item_index, (item_id, ids, target) in enumerate(prepared):
            prompt_length = int(ids.numel())
            x0 = torch.tensor(target + [eos] * (CANVAS - len(target)),
                              dtype=torch.long, device='cuda')
            content = torch.arange(CANVAS, device='cuda') < len(target) - 1
            for level_index, level in enumerate(plan['corruption_levels']):
                torch.manual_seed(plan['seed'] + item_index * 100 + level_index)
                corrupted = torch.rand(CANVAS, device='cuda') < level
                noise = torch.randint(vocab, (CANVAS,), device='cuda')
                canvas = torch.where(corrupted, noise, x0)
                all_attention = torch.ones((1, prompt_length + CANVAS),
                                           dtype=torch.bool, device='cuda')
                kwargs = {
                    'input_ids': ids.unsqueeze(0).to('cuda'),
                    'attention_mask': torch.ones((1, prompt_length),
                                                 dtype=torch.bool, device='cuda'),
                    'decoder_input_ids': canvas.unsqueeze(0),
                    'decoder_attention_mask': all_attention,
                    'decoder_position_ids': (
                        prompt_length + torch.arange(CANVAS, device='cuda'))[None, :],
                    'self_conditioning_logits': None,
                }
                logits = model(**kwargs).logits[0].float()
                ce = F.cross_entropy(logits, x0, reduction='none')
                predicted = logits.argmax(dim=-1)
                groups = {'content': content, 'eos': ~content,
                          'corrupted_content': content & corrupted,
                          'corrupted_eos': (~content) & corrupted}
                metrics = {}
                for name, mask in groups.items():
                    count = int(mask.sum())
                    metrics[name] = {
                        'tokens': count,
                        'mean_ce': float(ce[mask].mean()) if count else None,
                        'argmax_accuracy': float((predicted[mask] == x0[mask]).float().mean())
                        if count else None,
                    }
                observations.append({
                    'item_id': item_id, 'target_tokens_including_eos': len(target),
                    'prompt_tokens': prompt_length,
                    'corruption_level': level,
                    'realized_corrupted_tokens': int(corrupted.sum()),
                    'metrics': metrics,
                })
                torch.cuda.synchronize()
            print(json.dumps({'item_id': item_id, 'observations': len(observations),
                              'elapsed_seconds': time.time() - started}), flush=True)
    atomic_json(OUT / 'DIAGNOSTIC.json', {
        'schema': 'diffusiongemma-direct-exact2-content-loss-result-v1',
        'run_id': plan['run_id'], 'training_episodes_only': True,
        'not_an_arc_evaluation_score': True,
        'plan_sha256': sha(PLAN), 'train_sha256': sha(TRAIN),
        'prompts_sha256': sha(PROMPTS), 'adapter_sha256': sha(ADAPTER / 'adapter_model.safetensors'),
        'observations': observations,
        'elapsed_seconds': time.time() - started,
        'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30,
    })
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
