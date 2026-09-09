"""Validate the encoder-cache prototype with label-free generated candidates."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import statistics
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.benchmark_giotto_scoring_3090 import cached_scores
from src.modules import giotto as g


def gridkey(candidate):
    return json.dumps(candidate['grid'], separators=(',', ':'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20260909)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                local_files_only=True).to('cuda').eval()
    model.encoder.embed_tokens = model.shared
    model.decoder.embed_tokens = model.shared
    assert model.lm_head.weight.data_ptr() != model.shared.weight.data_ptr()
    settings = g.GiottoSettings(max_input_length=4096, max_target_length=1024,
        generation_num_views=4, generation_beam_size=2, inference_max_support_pairs=1)
    report = {'test_solutions_used': False, 'training': False, 'generation_views': 4,
              'beams_per_view': 2, 'generation_max_new_tokens': 1024, 'cases': []}
    def save():
        (args.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    for case in json.loads(args.panel.read_text()):
        entry = {'name': case['name'], 'task_id': case['task_id'], 'variants': {}}
        report['cases'].append(entry)
        candidate_file = args.output/f"{case['task_id']}_candidates.json"
        if candidate_file.exists():
            generation = json.loads(candidate_file.read_text())
        else:
            payload = g.build_giotto_inference_payload(case['task'], settings, seed=20260909)
            raw = []
            torch.cuda.synchronize()
            started = time.perf_counter()
            for view_index, (task, view) in enumerate(zip(payload['tasks'], payload['views'], strict=True)):
                prompt = g.format_task_prompt(task, settings.generation_traversal, settings.serialization_format)
                encoded = g._encode_text(tokenizer, prompt, settings.max_input_length, 'cuda', settings.serialization_format)
                with torch.inference_mode():
                    generated = model.generate(**encoded, max_new_tokens=1024, num_beams=2,
                        num_return_sequences=2, early_stopping=True, do_sample=False,
                        output_scores=True, return_dict_in_generate=True, use_cache=True,
                        eos_token_id=g._giotto_eos_token_ids(tokenizer))
                for i, sequence in enumerate(generated.sequences):
                    parsed = g.parse_candidate_token_ids(tokenizer, sequence.tolist(),
                        settings.generation_traversal, settings.serialization_format)
                    if g.is_grid(parsed):
                        raw.append({'grid': g.invert_view_on_output(parsed, view),
                            'occurrence_count': 1, 'beam_logprob': float(generated.sequences_scores[i]),
                            'source_views': [dict(view, beam_rank=i)]})
                print('GENERATED', case['name'], view_index+1, 'valid_so_far', len(raw), flush=True)
                del generated, encoded
            torch.cuda.synchronize()
            generation = {'seconds': time.perf_counter()-started, 'valid_raw': len(raw),
                          'candidates': g.deduplicate_candidates(raw)}
            candidate_file.write_text(json.dumps(generation, indent=2)+'\n')
        candidates = generation['candidates']
        entry.update(generation_seconds=generation['seconds'], valid_raw=generation['valid_raw'],
                     unique_candidates=len(candidates),
                     candidate_shapes=[[len(c['grid']), len(c['grid'][0])] for c in candidates])
        if len(candidates) < 2:
            entry['limitation'] = 'Insufficient distinct generated grids for ranking validation'
            save()
            continue
        original = g._batched_component_loglikelihoods
        def run(name):
            try:
                if name.startswith('cache'):
                    batch_size = int(name[-1])
                    g._batched_component_loglikelihoods = lambda m,t,d,r,s: cached_scores(m,t,r,s,batch_size)
                return g.score_candidates(case['task'], candidates, model, tokenizer, 'cuda',
                    replace(settings, scoring_batch_size=1))
            finally:
                g._batched_component_loglikelihoods = original
        baseline = run('baseline_b1')
        baseline_by_grid = {gridkey(c): c for c in baseline}
        baseline_order = [gridkey(c) for c in baseline]
        entry['baseline_rank'] = baseline_order
        for repeat in range(3):
            variants = ['baseline_b1', 'cache_b1', 'cache_b4']
            random.Random(20260909+repeat).shuffle(variants)
            for name in variants:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                result = run(name)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                ordered = [gridkey(c) for c in result]
                differences = [abs(a['loglikelihood']-b['loglikelihood']) for c in result
                    for a,b in zip(c['score_components'], baseline_by_grid[gridkey(c)]['score_components'], strict=True)]
                comparison = {'max_component_abs_error': max(differences),
                    'max_total_abs_error': max(abs(c['score']-baseline_by_grid[gridkey(c)]['score']) for c in result),
                    'rank_identical': ordered == baseline_order,
                    'top2_identical': ordered[:2] == baseline_order[:2]}
                data = entry['variants'].setdefault(name, {'seconds': [], 'comparisons': [], 'peak_allocated_bytes': []})
                data['seconds'].append(elapsed)
                data['comparisons'].append(comparison)
                data['peak_allocated_bytes'].append(torch.cuda.max_memory_allocated())
                data['median_seconds'] = statistics.median(data['seconds'])
                print('RESULT', case['name'], name, repeat, round(elapsed,3), comparison, flush=True)
                save()
        for data in entry['variants'].values():
            data['speedup'] = entry['variants']['baseline_b1']['median_seconds']/data['median_seconds']
        save()
    print('COMPLETE', args.output/'results.json', flush=True)


if __name__ == '__main__':
    main()
