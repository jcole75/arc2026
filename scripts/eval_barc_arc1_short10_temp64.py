#!/usr/bin/env python3
"""Match the frozen ARC-1 short10 AIRV64 run with 64 temperature samples."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import eval_barc_arc15_hard10 as barc
import eval_barc_arc1_short10_airv64 as airv
import eval_barc_airv8_arc15_hard10 as ranker
import eval_barc_color_alias_compat as aliases

RUN = barc.BASE / 'arc2026-runs/barc/arc1_eval_short10_temp64_base_20260912'
SAMPLES = 64
MAX_NEW_TOKENS = 1536
SEED = 20260912


def protocol(panel, ids):
    return {
        'task_ids': ids, 'panel_sha256': barc.digest(panel),
        'challenge_sha256': barc.digest(airv.CHALLENGES),
        'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
        'model_path': str(barc.MODEL), 'adapter': None,
        'source_commit': subprocess.check_output(['git', '-C', str(barc.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'samples_per_query': SAMPLES, 'temperature': 0.8, 'top_p': 1.0,
        'max_new_tokens': MAX_NEW_TOKENS, 'seed': SEED,
        'color_alias_worker_sha256': hashlib.sha256(aliases.WORKER.encode()).hexdigest(),
        'selection': 'Same partial-training rank and top-two distinct canonical outputs as AIRV64',
        'test_labels': 'Only score mode reads them after all candidates and selections complete',
        'script_sha256': barc.digest(__file__),
        'ranker_script_sha256': barc.digest(ranker.__file__),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm', 'numpy')},
    }


def generate(args):
    import fcntl
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with (args.run_root / 'generation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids = airv.task_ids(args.panel)
        data = json.loads(airv.CHALLENGES.read_text())
        assert all(set(test) == {'input'} for tid in ids for test in data[tid]['test'])
        receipt = protocol(args.panel, ids)
        target = args.run_root / 'protocol.json'
        if target.exists():
            assert json.loads(target.read_text()) == receipt, 'Resume protocol changed'
        barc.save(target, receipt)

        tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
        prompts = []
        for tid in ids:
            for qi in range(len(data[tid]['test'])):
                prompt = tokenizer.apply_chat_template(barc.messages(data[tid], qi), tokenize=False,
                                                       add_generation_prompt=True)
                prompts.append((tid, qi, prompt, len(tokenizer.encode(prompt, add_special_tokens=False))))
        barc.save(args.run_root / 'prompt_lengths.json', {f'{tid}:{qi}': n for tid, qi, _, n in prompts})
        print('PREFLIGHT', len(prompts), 'queries x', SAMPLES, 'samples; max prompt tokens',
              max(p[3] for p in prompts), flush=True)
        llm = LLM(model=str(barc.MODEL), dtype='bfloat16',
                  max_model_len=max(p[3] for p in prompts) + MAX_NEW_TOKENS,
                  gpu_memory_utilization=0.90, enforce_eager=True, max_num_seqs=16,
                  max_num_batched_tokens=4096, enable_prefix_caching=True, seed=SEED)
        barc.WORKER = aliases.WORKER
        for pi, (tid, qi, prompt, _) in enumerate(prompts):
            target = args.run_root / f'{tid}_{qi}.json'
            if target.exists():
                continue
            start = time.time()
            raw_path = args.run_root / f'{tid}_{qi}.raw.json'
            if raw_path.exists():
                raw = json.loads(raw_path.read_text())
            else:
                output = llm.generate([prompt], SamplingParams(n=SAMPLES, temperature=0.8, top_p=1.0,
                                      max_tokens=MAX_NEW_TOKENS, seed=SEED + pi), use_tqdm=False)[0]
                raw = [{'text': item.text, 'tokens': len(item.token_ids),
                        'finish_reason': item.finish_reason} for item in output.outputs]
                assert len(raw) == SAMPLES
                barc.save(raw_path, raw)
            assert len(raw) == SAMPLES
            codes = [barc.parse_code(row['text']) for row in raw]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                executions = list(pool.map(lambda code: barc.execute(code, data[tid], qi, args.run_root), codes))
            rows = [dict(row, code=code, execution=execution, canonical_prediction=execution.get('prediction'),
                         view=f'temp_{i:02d}')
                    for i, (row, code, execution) in enumerate(zip(raw, codes, executions))]
            barc.save(target, {'task_id': tid, 'test_index': qi, 'samples': rows,
                               'top2': ranker.rank_views(rows), 'seconds': time.time() - start})
            print('FINISHED', tid, qi, 'valid test',
                  sum(row['canonical_prediction'] is not None for row in rows),
                  'tokens', sum(row['tokens'] for row in rows),
                  'seconds', round(time.time() - start, 1), flush=True)
        barc.save(args.run_root / 'generation_complete.json', {
            'queries': len(prompts), 'candidates_per_query': SAMPLES, 'finished_at': time.time()})


def score(args):
    assert (args.run_root / 'generation_complete.json').exists()
    ids = airv.task_ids(args.panel)
    gold = json.loads(airv.SOLUTIONS.read_text())
    rows = []
    for tid in ids:
        for qi, answer in enumerate(gold[tid]):
            record = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            top2 = record['top2']
            candidates = record['samples']
            assert len(candidates) == SAMPLES
            rows.append({
                'task_id': tid, 'test_index': qi,
                'top1': aliases.metric(top2[0]['grid'] if top2 else None, answer),
                'top2_any': any(item['grid'] == answer for item in top2),
                'selected_training_ranks': [item['training_rank'] for item in top2],
                'parsed_programs': sum(row['code'] is not None for row in candidates),
                'valid_test_grids': sum(row['canonical_prediction'] is not None for row in candidates),
                'any_exact_training_pair': sum(any(c.get('exact') for c in row['execution'].get('checks', []))
                                               for row in candidates),
                'truncated_samples': sum(row['finish_reason'] == 'length' for row in candidates),
                'generated_tokens': sum(row['tokens'] for row in candidates),
            })
    metrics = [row['top1'] for row in rows]
    result = {
        'tasks': len(ids), 'queries': len(rows), 'candidates_per_query': SAMPLES,
        'top1_exact_queries': sum(m['exact'] for m in metrics),
        'top2_exact_queries': sum(row['top2_any'] for row in rows),
        'correct_shapes': sum(m['shape'] for m in metrics),
        'matching_pixels': sum(m['matches'] for m in metrics),
        'total_pixels': sum(m['pixels'] for m in metrics),
        'pooled_pixel_accuracy': sum(m['matches'] for m in metrics) / sum(m['pixels'] for m in metrics),
        'mean_query_pixel_accuracy': sum(m['accuracy'] for m in metrics) / len(metrics),
        'parsed_programs': sum(row['parsed_programs'] for row in rows),
        'valid_test_grids': sum(row['valid_test_grids'] for row in rows),
        'any_exact_training_pair': sum(row['any_exact_training_pair'] for row in rows),
        'truncated_samples': sum(row['truncated_samples'] for row in rows),
        'generated_tokens': sum(row['generated_tokens'] for row in rows),
        'panel_sha256': barc.digest(args.panel),
        'solutions_sha256': barc.digest(airv.SOLUTIONS),
        'protocol_sha256': barc.digest(args.run_root / 'protocol.json'),
        'records': rows,
    }
    barc.save(args.run_root / 'score.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'score'))
    parser.add_argument('--panel', type=Path, default=airv.PANEL)
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    (generate if args.mode == 'generate' else score)(args)
