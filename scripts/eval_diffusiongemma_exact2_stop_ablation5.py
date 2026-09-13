#!/usr/bin/env python3
"""Paired in-sample reconstruction with and without adaptive denoising stop."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from eval_diffusiongemma_direct_holdout15 import parse_board


DATA = Path('/data')
OUT = Path('/output')
ARMS = ('default_stop', 'full_64_steps')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main() -> None:
    assert not (OUT / 'STARTED').exists(), 'immutable run already started'
    plan = json.loads((DATA / 'PLAN.json').read_text())
    prompts = json.loads((DATA / 'PROMPTS.json').read_text())
    assert plan['schema'] == 'diffusiongemma-exact2-stop-ablation5-v1'
    assert len(prompts) == plan['item_count'] == 5
    assert [row['item_id'] for row in prompts] == plan['item_ids']
    assert plan['arms'] == list(ARMS)
    assert plan['samples_per_item_per_arm'] == 16
    assert plan['generation_batch_size'] == 12
    assert sha(DATA / 'PROMPTS.json') == plan['prompts_sha256']
    assert sha(Path('/adapter/adapter_model.safetensors')) == plan['adapter_sha256']
    assert all(row['target_available_to_generator'] is False for row in prompts)
    assert all(row['messages'][-1]['role'] == 'user' for row in prompts)
    assert all(set(msg['content']) <= set('abcdefghij\n')
               for row in prompts for msg in row['messages'])
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    (OUT / 'STARTED').write_text(str(started) + '\n')

    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    tokenizer = processor.tokenizer
    base = DiffusionGemmaForBlockDiffusion.from_pretrained(
        '/model', torch_dtype=torch.bfloat16, device_map='cuda', local_files_only=True)
    model = PeftModel.from_pretrained(base, '/adapter', is_trainable=False)
    model.eval()
    generation = copy.deepcopy(model.generation_config)
    assert generation.stability_threshold is not None
    assert generation.confidence_threshold is not None
    generation.max_denoising_steps = 64
    generation.max_new_tokens = 256
    full_steps = copy.deepcopy(generation)
    full_steps.stability_threshold = None
    full_steps.confidence_threshold = None
    full_steps.validate()

    encoded = []
    for row in prompts:
        ids = processor.apply_chat_template(row['messages'], tokenize=True,
                                            add_generation_prompt=True,
                                            return_tensors='pt')[0]
        assert ids.numel() <= 2048
        encoded.append((row['item_id'], ids))
    save(OUT / 'CONFIG.json', {
        'run_id': plan['run_id'], 'model_load_seconds': time.time() - started,
        'default_stability_threshold': generation.stability_threshold,
        'default_confidence_threshold': generation.confidence_threshold,
        'max_denoising_steps': 64, 'max_new_tokens': 256,
        'query_targets_available': False,
    })

    count = 0
    with (OUT / 'records.jsonl').open('w', buffering=1) as stream:
        for rank, (item_id, ids) in enumerate(encoded):
            for arm, config in ((ARMS[0], generation), (ARMS[1], full_steps)):
                for offset, batch in ((0, 12), (12, 4)):
                    seed = plan['seed'] + rank * 1000 + offset
                    torch.manual_seed(seed)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    with torch.inference_mode():
                        output = model.generate(
                            input_ids=ids.unsqueeze(0).repeat(batch, 1).to('cuda'),
                            generation_config=config)
                    torch.cuda.synchronize()
                    batch_seconds = time.time() - t0
                    sequences = output.sequences if hasattr(output, 'sequences') else output
                    assert sequences.shape[0] == batch
                    for sample in range(batch):
                        raw = tokenizer.decode(sequences[sample, ids.numel():].tolist(),
                                               skip_special_tokens=True)
                        stream.write(json.dumps({
                            'item_id': item_id, 'arm': arm,
                            'sample_index': offset + sample, 'seed_batch': seed,
                            'prompt_tokens': int(ids.numel()),
                            'raw_text': raw, 'prediction': parse_board(raw),
                            'batch_seconds': batch_seconds,
                            'elapsed_seconds_since_start': time.time() - started,
                        }, separators=(',', ':')) + '\n')
                        count += 1
                    save(OUT / 'PROGRESS.json', {
                        'completed_samples': count, 'planned_samples': 160,
                        'item_id': item_id, 'arm': arm,
                        'elapsed_seconds': time.time() - started,
                    })
                    print(json.dumps({'completed_samples': count, 'item_id': item_id,
                                      'arm': arm, 'batch_seconds': batch_seconds}), flush=True)
    assert count == 160
    (OUT / 'COMPLETED').write_text(str(time.time()) + '\n')


if __name__ == '__main__':
    main()
