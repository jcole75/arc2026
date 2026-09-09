"""Bounded, label-free Giotto scoring throughput and numerical-parity probe.

Uses training-challenge prompts and synthetic candidate grids, never test
solutions. Cache scope is one scoring call/model state. No production patches,
fine-tuning, checkpoint writes, or Kaggle actions are performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from src.modules import giotto as g


@torch.inference_mode()
def cached_scores(model, tokenizer, records, settings, batch_size):
    """Cache exact encoder inputs, batching decoder targets within each key."""
    by_text = {}
    groups = defaultdict(list)
    for i, record in enumerate(records):
        text = record['prompt_text']
        if text not in by_text:
            encoded = g._encode_text(tokenizer, text, settings.max_input_length,
                                     'cuda', settings.serialization_format)
            key = tuple((name, tuple(value.shape), tuple(value.flatten().tolist()))
                        for name, value in sorted(encoded.items()))
            by_text[text] = (key, encoded)
        key, encoded = by_text[text]
        groups[key].append((i, record, encoded))
    scores = [None] * len(records)
    for group in groups.values():
        encoded = group[0][2]
        hidden = model.get_encoder()(**encoded, return_dict=True).last_hidden_state
        for start in range(0, len(group), batch_size):
            chunk = group[start:start + batch_size]
            labels = g._encode_target_texts(tokenizer,
                [r['target_text'] for _, r, _ in chunk], settings.max_target_length, 'cuda')
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            labels = labels.clone()
            labels[labels == pad_id] = -100
            n = len(chunk)
            expanded = hidden if n == 1 else hidden.expand(n, -1, -1).contiguous()
            mask = encoded.get('attention_mask')
            if mask is not None and n != 1:
                mask = mask.expand(n, -1).contiguous()
            out = model(encoder_outputs=BaseModelOutput(last_hidden_state=expanded),
                        attention_mask=mask, labels=labels)
            safe = labels.masked_fill(labels < 0, 0)
            values = (torch.log_softmax(out.logits, -1).gather(-1, safe.unsqueeze(-1))
                      .squeeze(-1) * labels.ne(-100)).sum(1)
            for (i, _, _), value in zip(chunk, values.tolist(), strict=True):
                scores[i] = float(value)
            del out, values
    return scores


def records_for(task, candidates, tokenizer, settings):
    captured = []
    original = g._batched_component_loglikelihoods
    def capture(_m, _t, _d, records, _s):
        captured.extend(records)
        return [0.0] * len(records)
    g._batched_component_loglikelihoods = capture
    try:
        g.score_candidates(task, candidates, None, tokenizer, 'cpu', settings)
    finally:
        g._batched_component_loglikelihoods = original
    return captured


def panel(tokenizer, path, settings, candidate_count):
    tasks = json.loads(path.read_text())
    choices = []
    for key, task in sorted(tasks.items()):
        if not task.get('train') or not task.get('test'):
            continue
        stripped = {'train': task['train'][:1], 'test': [{'input': task['test'][0]['input']}]}
        prompt = g.format_task_prompt(stripped, 'row_by_row', settings.serialization_format)
        ids = g._encode_text(tokenizer, prompt, settings.max_input_length, 'cpu')
        length = ids['input_ids'].shape[1]
        grid = stripped['test'][0]['input']
        target_length = len(grid) * (len(grid[0]) + 2) + 4
        if len(grid)*len(grid[0]) >= 8:
            choices.append((key, stripped, length, target_length))
    selected = []
    used = set()
    for name, plen, tlen in [('short', 256, 80), ('medium', 1024, 300), ('long', 2750, 800)]:
        chosen = min((c for c in choices if c[0] not in used),
                     key=lambda c: abs(c[2] - plen) + abs(c[3] - tlen))
        key, task, length, target_length = chosen
        used.add(key)
        grid = task['test'][0]['input']
        candidates = []
        for i in range(candidate_count):
            mutated = [row[:] for row in grid]
            if i:
                row, col = divmod((i * 17) % (len(grid)*len(grid[0])), len(grid[0]))
                mutated[row][col] = (mutated[row][col] + 1 + i % 9) % 10
            candidates.append({'grid': mutated, 'occurrence_count': 1, 'beam_logprob': 0.0})
        assert len({json.dumps(c['grid']) for c in candidates}) == candidate_count
        records = records_for(task, candidates, tokenizer, settings)
        selected.append({'name': name, 'task_id': key, 'input_tokens': length,
                         'nominal_target_tokens': target_length, 'records': records,
                         'candidates': candidates, 'task': task})
    return selected


def ranking(scores, records, count):
    total = [0.0] * count
    for score, record in zip(scores, records, strict=True):
        total[record['candidate_position']] += score
    return total, sorted(range(count), key=lambda i: (-total[i], i))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--challenges', type=Path, default=Path('data/arc-agi-2_training_challenges.json'))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--candidates', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20260909)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    settings = g.GiottoSettings(max_input_length=4096, max_target_length=1000,
                               scoring_use_d4=True, scoring_traversals=('row_by_row',))
    cases = panel(tokenizer, args.challenges, settings, args.candidates)
    (args.output/'panel.json').write_text(json.dumps(cases, indent=2)+'\n')
    print('PANEL', [{k: c[k] for k in ('name', 'task_id', 'input_tokens', 'nominal_target_tokens')} for c in cases], flush=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda').eval()
    # The released checkpoint has one shared encoder/decoder embedding table,
    # but a separate trained lm_head. Repair only the shared input references.
    model.encoder.embed_tokens = model.shared
    model.decoder.embed_tokens = model.shared
    assert model.lm_head.weight.data_ptr() != model.shared.weight.data_ptr()
    meta = {'torch': torch.__version__, 'transformers': transformers.__version__,
            'gpu': torch.cuda.get_device_name(), 'dtype': str(next(model.parameters()).dtype),
            'model': str(args.model.resolve()), 'model_config_sha256': hashlib.sha256((args.model/'config.json').read_bytes()).hexdigest(),
            'data_sha256': hashlib.sha256(args.challenges.read_bytes()).hexdigest(),
            'model_parameters': sum(p.numel() for p in model.parameters()),
            'training': False, 'synthetic_candidates': True, 'test_solutions_used': False,
            'repeats': args.repeats, 'candidates': args.candidates,
            'cache_construction_included_in_timing': True}
    report = {'metadata': meta, 'cases': []}
    variants = [('baseline_b1', False, 1), ('batch_b2', False, 2), ('batch_b4', False, 4),
                ('cache_b1', True, 1), ('cache_b2', True, 2), ('cache_b4', True, 4)]
    def save():
        (args.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    for case in cases:
        records = case['records']
        entry = {k: case[k] for k in ('name', 'task_id', 'input_tokens', 'nominal_target_tokens')}
        entry.update(records=len(records), distinct_prompt_texts=len({r['prompt_text'] for r in records}), variants={})
        report['cases'].append(entry)
        def run(cached, batch_size, subset=records):
            if cached:
                return cached_scores(model, tokenizer, subset, settings, batch_size)
            return g._batched_component_loglikelihoods(model, tokenizer, 'cuda', subset,
                replace(settings, scoring_batch_size=batch_size))
        baseline = run(False, 1)
        base_totals, base_order = ranking(baseline, records, args.candidates)
        entry['baseline_scores'] = baseline
        entry['baseline_candidate_totals'] = base_totals
        entry['baseline_rank'] = base_order
        for name, cached, bs in variants:
            try:
                run(cached, bs, records[:max(2, bs)])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                entry['variants'][name] = {'error': 'OOM during warmup'}
        for repeat in range(args.repeats):
            order = variants[:]
            random.Random(20260909 + repeat).shuffle(order)
            for name, cached, bs in order:
                data = entry['variants'].setdefault(name, {'seconds': [], 'peak_allocated_bytes': [], 'comparisons': []})
                if 'error' in data:
                    continue
                try:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    scores = run(cached, bs)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    totals, ranked = ranking(scores, records, args.candidates)
                    comparison = {'max_component_abs_error': max(abs(a-b) for a,b in zip(scores,baseline,strict=True)),
                                  'max_total_abs_error': max(abs(a-b) for a,b in zip(totals,base_totals,strict=True)),
                                  'rank_identical': ranked == base_order,
                                  'top2_identical': ranked[:2] == base_order[:2], 'rank': ranked}
                    data['seconds'].append(elapsed)
                    data['peak_allocated_bytes'].append(torch.cuda.max_memory_allocated())
                    data['comparisons'].append(comparison)
                    data['median_seconds'] = statistics.median(data['seconds'])
                    print('RESULT', case['name'], name, repeat, round(elapsed, 3), comparison, flush=True)
                except torch.cuda.OutOfMemoryError:
                    data['error'] = 'OOM'
                    torch.cuda.empty_cache()
                save()
        base_time = entry['variants']['baseline_b1']['median_seconds']
        for data in entry['variants'].values():
            if data.get('median_seconds'):
                data['speedup'] = base_time / data['median_seconds']
        save()
    print('COMPLETE', args.output/'results.json', flush=True)


if __name__ == '__main__':
    main()
