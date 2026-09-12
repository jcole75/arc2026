#!/usr/bin/env python3
"""Equal-candidate BARC AIRV: 8 geometric views x 8 color relabelings."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import eval_barc_arc15_hard10 as barc
import eval_barc_airv8_arc15_hard10 as airv
import eval_barc_color_alias_compat as aliases
from src.modules.arc_tools import GEOM_TRANSFORMS

RUN = barc.BASE / 'arc2026-runs/barc/arc15_hard10_airv64_greedy_partial_20260912'
SHIFTS = tuple(range(8))
VIEWS = airv.VIEWS
MAX_NEW_TOKENS = 1536


def recolor(grid, shift):
    """Fix background 0; cyclically relabel the other nine ARC colors."""
    return [[0 if color == 0 else 1 + (color - 1 + shift) % 9 for color in row]
            for row in grid]


def inverse_recolor(grid, shift):
    return recolor(grid, -shift)


def transform_task(task, view, shift):
    geometry = airv.transform_task(task, view)
    if shift == 0:
        return geometry
    return {
        'train': [{'input': recolor(p['input'], shift), 'output': recolor(p['output'], shift)}
                  for p in geometry['train']],
        'test': [{'input': recolor(p['input'], shift)} for p in geometry['test']],
    }


def inverse_prediction(prediction, view, shift):
    if prediction is None:
        return None
    _, inverse_geometry = GEOM_TRANSFORMS[view]
    return inverse_geometry(inverse_recolor(prediction, shift))


def candidate_id(view, shift):
    return f'{view}_color{shift}'


def protocol():
    return {
        'task_ids': barc.TASKS, 'geometry_views': list(VIEWS), 'color_shifts': list(SHIFTS),
        'color_permutation': '0 fixed; colors 1..9 cyclically relabeled by shift modulo 9',
        'candidates_per_query': len(VIEWS) * len(SHIFTS),
        'reused_candidates': 'The eight shift-0 geometric views per task from the completed AIRV8 run; no new inference for these',
        'reused_protocol_sha256': barc.digest(airv.RUN / 'protocol.json'),
        'baseline_protocol_sha256': barc.digest(barc.RUN / 'protocol.json'),
        'challenge_sha256': barc.digest(barc.CHALLENGES),
        'geometry_source_sha256': barc.digest(barc.ROOT / 'src/modules/arc_tools.py'),
        'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
        'source_commit': subprocess.check_output(['git', '-C', str(barc.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'temperature': 0.0, 'max_new_tokens': MAX_NEW_TOKENS,
        'seed': 20260913, 'dtype': 'bfloat16',
        'color_alias_worker_sha256': hashlib.sha256(aliases.WORKER.encode()).hexdigest(),
        'ranking': 'Same partial training verification and top-two distinct canonical outputs as AIRV8',
        'test_labels': 'Only opened in score mode after all 640 candidates are selected',
        'script_sha256': barc.digest(__file__),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm', 'numpy')},
    }


def reused_row(tid, qi, view):
    original = json.loads((airv.RUN / f'{tid}_{qi}_{view}.json').read_text())
    checked = json.loads((aliases.AIRV_OUTPUT / f'{tid}_{qi}.json').read_text())
    execution = next(row['execution'] for row in checked['views'] if row['view'] == view)
    return {
        'task_id': tid, 'test_index': qi, 'view': candidate_id(view, 0),
        'geometry_view': view, 'color_shift': 0, 'source': 'reused_airv8_alias_compatible',
        'text': original['text'], 'tokens': original['tokens'],
        'finish_reason': original['finish_reason'], 'code': original['code'],
        'execution': execution, 'canonical_prediction': airv.inverse_prediction(execution.get('prediction'), view),
    }


def generate(args):
    import fcntl
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with (args.run_root / 'generation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (airv.RUN / 'generation_complete.json').exists()
        assert (aliases.AIRV_OUTPUT / 'selection_complete.json').exists()
        data = json.loads(barc.CHALLENGES.read_text())
        assert all(set(test) == {'input'} for tid in barc.TASKS for test in data[tid]['test'])
        receipt = protocol()
        existing = args.run_root / 'protocol.json'
        if existing.exists():
            assert json.loads(existing.read_text()) == receipt, 'Resume protocol changed'
        barc.save(existing, receipt)
        tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
        prompts = {}
        for tid in barc.TASKS:
            for qi in range(len(data[tid]['test'])):
                for shift in SHIFTS:
                    for view in VIEWS:
                        task = transform_task(data[tid], view, shift)
                        messages = barc.messages(task, qi)
                        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        prompts[(tid, qi, view, shift)] = prompt
        lengths = {f'{tid}:{qi}:{view}:{shift}': len(tokenizer.encode(prompt, add_special_tokens=False))
                   for (tid, qi, view, shift), prompt in prompts.items()}
        barc.save(args.run_root / 'prompt_lengths.json', lengths)
        print('PREFLIGHT', len(prompts), 'candidates; max prompt tokens', max(lengths.values()), flush=True)
        for tid in barc.TASKS:
            for qi in range(len(data[tid]['test'])):
                for view in VIEWS:
                    target = args.run_root / f'{tid}_{qi}_{candidate_id(view, 0)}.json'
                    if not target.exists():
                        barc.save(target, reused_row(tid, qi, view))
        llm = LLM(model=str(barc.MODEL), dtype='bfloat16',
                  max_model_len=max(lengths.values()) + MAX_NEW_TOKENS,
                  gpu_memory_utilization=0.90, enforce_eager=True, max_num_seqs=16,
                  max_num_batched_tokens=4096, enable_prefix_caching=True, seed=20260913)
        barc.WORKER = aliases.WORKER
        for tid in barc.TASKS:
            for qi in range(len(data[tid]['test'])):
                for view in VIEWS:
                    pending = [(shift, args.run_root / f'{tid}_{qi}_{candidate_id(view, shift)}.json')
                               for shift in SHIFTS[1:]
                               if not (args.run_root / f'{tid}_{qi}_{candidate_id(view, shift)}.json').exists()]
                    if not pending:
                        continue
                    start = time.time()
                    outputs = llm.generate([prompts[(tid, qi, view, shift)] for shift, _ in pending],
                                           SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS,
                                                          seed=20260913), use_tqdm=False)
                    generated = [(shift, target, output.outputs[0])
                                 for (shift, target), output in zip(pending, outputs)]
                    assert len(generated) == len(pending)
                    codes = [barc.parse_code(output.text) for _, _, output in generated]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        executions = list(pool.map(
                            lambda item: barc.execute(item[1], transform_task(data[tid], view, item[0]), qi, args.run_root),
                            [(shift, code) for (shift, _, _), code in zip(generated, codes)]))
                    batch_seconds = time.time() - start
                    for (shift, target, output), code, execution in zip(generated, codes, executions):
                        row = {
                            'task_id': tid, 'test_index': qi, 'view': candidate_id(view, shift),
                            'geometry_view': view, 'color_shift': shift, 'source': 'new_greedy_inference',
                            'text': output.text, 'tokens': len(output.token_ids),
                            'finish_reason': output.finish_reason, 'code': code,
                            'execution': execution,
                            'canonical_prediction': inverse_prediction(execution.get('prediction'), view, shift),
                            'generation_batch_seconds': batch_seconds,
                        }
                        barc.save(target, row)
                    print('BATCH', tid, qi, view, 'colors', [s for s, _ in pending],
                          'valid test', sum(e.get('prediction') is not None for e in executions),
                          'seconds', round(batch_seconds, 1), flush=True)
                rows = [json.loads((args.run_root / f'{tid}_{qi}_{candidate_id(view, shift)}.json').read_text())
                        for shift in SHIFTS for view in VIEWS]
                assert len(rows) == 64 and len({r['view'] for r in rows}) == 64
                barc.save(args.run_root / f'{tid}_{qi}.json', {
                    'task_id': tid, 'test_index': qi, 'candidates': [r['view'] for r in rows],
                    'top2': airv.rank_views(rows),
                })
                print('SELECTED', tid, qi, flush=True)
        barc.save(args.run_root / 'generation_complete.json', {
            'queries': sum(len(data[t]['test']) for t in barc.TASKS),
            'candidates_per_query': 64, 'finished_at': time.time(),
        })


def score(args):
    assert (args.run_root / 'generation_complete.json').exists()
    assert (aliases.BASELINE_OUTPUT / 'selection_complete.json').exists()
    gold = json.loads(barc.SOLUTIONS.read_text())
    records = []
    for tid in barc.TASKS:
        for qi, answer in enumerate(gold[tid]):
            selected = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            baseline = json.loads((aliases.BASELINE_OUTPUT / f'{tid}_{qi}.json').read_text())
            airv_top2 = selected['top2']
            base_top2 = baseline['top2']
            rows = [json.loads((args.run_root / f'{tid}_{qi}_{candidate_id(view, shift)}.json').read_text())
                    for shift in SHIFTS for view in VIEWS]
            records.append({
                'task_id': tid, 'test_index': qi,
                'baseline_top1': aliases.metric(base_top2[0]['grid'] if base_top2 else None, answer),
                'baseline_top2_any': any(item['grid'] == answer for item in base_top2),
                'airv64_top1': aliases.metric(airv_top2[0]['grid'] if airv_top2 else None, answer),
                'airv64_top2_any': any(item['grid'] == answer for item in airv_top2),
                'airv64_training_ranks': [item['training_rank'] for item in airv_top2],
                'airv64_valid_test_grids': sum(row['canonical_prediction'] is not None for row in rows),
                'airv64_parsed_programs': sum(row['code'] is not None for row in rows),
                'airv64_generated_tokens': sum(row['tokens'] for row in rows),
            })
    result = {
        'tasks': len(barc.TASKS), 'queries': len(records),
        'candidates_per_query': 64, 'solutions_sha256': barc.digest(barc.SOLUTIONS),
        'baseline_protocol_sha256': barc.digest(barc.RUN / 'protocol.json'),
        'airv64_protocol_sha256': barc.digest(args.run_root / 'protocol.json'),
        'records': records,
    }
    for name in ('baseline', 'airv64'):
        metrics = [r[f'{name}_top1'] for r in records]
        result[name] = {
            'top1_exact_queries': sum(m['exact'] for m in metrics),
            'top2_exact_queries': sum(r[f'{name}_top2_any'] for r in records),
            'correct_shapes': sum(m['shape'] for m in metrics),
            'matching_pixels': sum(m['matches'] for m in metrics),
            'total_pixels': sum(m['pixels'] for m in metrics),
            'pooled_pixel_accuracy': sum(m['matches'] for m in metrics) / sum(m['pixels'] for m in metrics),
            'mean_query_pixel_accuracy': sum(m['accuracy'] for m in metrics) / len(metrics),
        }
    result['airv64'].update({
        'valid_test_grids': sum(r['airv64_valid_test_grids'] for r in records),
        'parsed_programs': sum(r['airv64_parsed_programs'] for r in records),
        'generated_tokens': sum(r['airv64_generated_tokens'] for r in records),
    })
    barc.save(args.run_root / 'matched_comparison_score.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'score'))
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    (generate if args.mode == 'generate' else score)(args)
