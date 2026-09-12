#!/usr/bin/env python3
"""BARC AIRV64 inference on the frozen ten shortest ARC-1 evaluation tasks."""
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import eval_barc_arc15_hard10 as barc
import eval_barc_airv8_arc15_hard10 as airv8
import eval_barc_airv64_arc15_hard10 as airv64
import eval_barc_color_alias_compat as aliases

CHALLENGES = barc.ROOT / 'data/arc-agi-1_evaluation_challenges.json'
SOLUTIONS = barc.ROOT / 'data/arc-agi-1_evaluation_solutions.json'
PANEL = barc.ROOT / 'docs/experiments/barc_arc1_eval_short10_panel_20260912.json'
RUN = barc.BASE / 'arc2026-runs/barc/arc1_eval_short10_airv64_base_20260912'


def task_ids(panel):
    receipt = json.loads(panel.read_text())
    assert receipt['challenge_sha256'] == barc.digest(CHALLENGES)
    ids = [row['task_id'] for row in receipt['selected']]
    assert len(ids) == 10 and len(set(ids)) == 10
    return ids


def adapter_receipt(path):
    if path is None:
        return None
    weights = path / 'adapter_model.safetensors'
    assert weights.exists(), weights
    return {'path': str(path.resolve()), 'weights_sha256': barc.digest(weights),
            'config_sha256': barc.digest(path / 'adapter_config.json')}


def protocol(args, ids):
    return {
        'task_ids': ids, 'panel_sha256': barc.digest(args.panel),
        'challenge_sha256': barc.digest(CHALLENGES),
        'model_revision': '12052180d2fe61e7bddf7e945b69fd94ab11b655',
        'model_path': str(barc.MODEL), 'adapter': adapter_receipt(args.adapter_path),
        'source_commit': subprocess.check_output(['git', '-C', str(barc.SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        'views': list(airv64.VIEWS), 'color_shifts': list(airv64.SHIFTS),
        'candidates_per_query': 64, 'temperature': 0.0,
        'max_new_tokens': airv64.MAX_NEW_TOKENS, 'seed': 20260914,
        'color_alias_worker_sha256': hashlib.sha256(aliases.WORKER.encode()).hexdigest(),
        'selection': 'Same partial-training rank and top-two distinct canonical outputs as hard10 AIRV64',
        'test_labels': 'Only score mode reads them after all candidates and selections complete',
        'script_sha256': barc.digest(__file__),
        'augmentation_script_sha256': barc.digest(airv64.__file__),
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm', 'numpy')},
    }


def generate(args):
    import fcntl
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with (args.run_root / 'generation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids = task_ids(args.panel)
        data = json.loads(CHALLENGES.read_text())
        assert all(set(test) == {'input'} for tid in ids for test in data[tid]['test'])
        receipt = protocol(args, ids)
        target = args.run_root / 'protocol.json'
        if target.exists():
            assert json.loads(target.read_text()) == receipt, 'Resume protocol changed'
        barc.save(target, receipt)
        tokenizer = AutoTokenizer.from_pretrained(barc.MODEL, local_files_only=True)
        prompts = {}
        lengths = {}
        for tid in ids:
            for qi in range(len(data[tid]['test'])):
                for view in airv64.VIEWS:
                    for shift in airv64.SHIFTS:
                        task = airv64.transform_task(data[tid], view, shift)
                        prompt = tokenizer.apply_chat_template(barc.messages(task, qi), tokenize=False,
                                                               add_generation_prompt=True)
                        key = (tid, qi, view, shift)
                        prompts[key] = prompt
                        lengths[f'{tid}:{qi}:{view}:{shift}'] = len(tokenizer.encode(prompt, add_special_tokens=False))
        barc.save(args.run_root / 'prompt_lengths.json', lengths)
        print('PREFLIGHT', len(prompts), 'candidates; max prompt tokens', max(lengths.values()), flush=True)
        llm_kwargs = {'model': str(barc.MODEL), 'dtype': 'bfloat16',
                      'max_model_len': max(lengths.values()) + airv64.MAX_NEW_TOKENS,
                      'gpu_memory_utilization': 0.90, 'enforce_eager': True,
                      'max_num_seqs': 16, 'max_num_batched_tokens': 4096,
                      'enable_prefix_caching': True, 'seed': 20260914}
        lora_request = None
        if args.adapter_path is not None:
            from vllm.lora.request import LoRARequest
            config = json.loads((args.adapter_path / 'adapter_config.json').read_text())
            llm_kwargs.update(enable_lora=True, max_lora_rank=max(8, config['r']))
            lora_request = LoRARequest('barc-arc1-short10-grpo', 1, str(args.adapter_path))
        llm = LLM(**llm_kwargs)
        barc.WORKER = aliases.WORKER
        for tid in ids:
            for qi in range(len(data[tid]['test'])):
                for view in airv64.VIEWS:
                    pending = [(shift, args.run_root / f'{tid}_{qi}_{airv64.candidate_id(view, shift)}.json')
                               for shift in airv64.SHIFTS
                               if not (args.run_root / f'{tid}_{qi}_{airv64.candidate_id(view, shift)}.json').exists()]
                    if not pending:
                        continue
                    start = time.time()
                    outputs = llm.generate([prompts[(tid, qi, view, shift)] for shift, _ in pending],
                                           SamplingParams(temperature=0.0, max_tokens=airv64.MAX_NEW_TOKENS,
                                                          seed=20260914),
                                           lora_request=lora_request, use_tqdm=False)
                    generated = [(shift, path, output.outputs[0]) for (shift, path), output in zip(pending, outputs)]
                    assert len(generated) == len(pending)
                    codes = [barc.parse_code(output.text) for _, _, output in generated]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        executions = list(pool.map(
                            lambda item: barc.execute(item[1], airv64.transform_task(data[tid], view, item[0]),
                                                      qi, args.run_root),
                            [(shift, code) for (shift, _, _), code in zip(generated, codes)]))
                    seconds = time.time() - start
                    for (shift, path, output), code, execution in zip(generated, codes, executions):
                        barc.save(path, {
                            'task_id': tid, 'test_index': qi,
                            'view': airv64.candidate_id(view, shift),
                            'geometry_view': view, 'color_shift': shift,
                            'text': output.text, 'tokens': len(output.token_ids),
                            'finish_reason': output.finish_reason, 'code': code,
                            'execution': execution,
                            'canonical_prediction': airv64.inverse_prediction(execution.get('prediction'), view, shift),
                            'generation_batch_seconds': seconds,
                        })
                    print('BATCH', tid, qi, view, 'valid test',
                          sum(e.get('prediction') is not None for e in executions),
                          'seconds', round(seconds, 1), flush=True)
                rows = [json.loads((args.run_root / f'{tid}_{qi}_{airv64.candidate_id(view, shift)}.json').read_text())
                        for shift in airv64.SHIFTS for view in airv64.VIEWS]
                assert len(rows) == 64 and len({row['view'] for row in rows}) == 64
                barc.save(args.run_root / f'{tid}_{qi}.json', {
                    'task_id': tid, 'test_index': qi,
                    'candidates': [row['view'] for row in rows],
                    'top2': airv8.rank_views(rows),
                })
                print('SELECTED', tid, qi, flush=True)
        barc.save(args.run_root / 'generation_complete.json', {
            'queries': sum(len(data[tid]['test']) for tid in ids),
            'candidates_per_query': 64, 'finished_at': time.time(),
        })


def score(args):
    assert (args.run_root / 'generation_complete.json').exists()
    ids = task_ids(args.panel)
    gold = json.loads(SOLUTIONS.read_text())
    rows = []
    for tid in ids:
        for qi, answer in enumerate(gold[tid]):
            selected = json.loads((args.run_root / f'{tid}_{qi}.json').read_text())
            top2 = selected['top2']
            candidates = [json.loads((args.run_root / f'{tid}_{qi}_{cid}.json').read_text())
                          for cid in selected['candidates']]
            rows.append({
                'task_id': tid, 'test_index': qi,
                'top1': aliases.metric(top2[0]['grid'] if top2 else None, answer),
                'top2_any': any(item['grid'] == answer for item in top2),
                'selected_training_ranks': [item['training_rank'] for item in top2],
                'parsed_programs': sum(row['code'] is not None for row in candidates),
                'valid_test_grids': sum(row['canonical_prediction'] is not None for row in candidates),
                'any_exact_training_pair': sum(any(c.get('exact') for c in row['execution'].get('checks',[]))
                                               for row in candidates),
                'generated_tokens': sum(row['tokens'] for row in candidates),
            })
    metrics = [row['top1'] for row in rows]
    result = {
        'tasks': len(ids), 'queries': len(rows), 'candidates_per_query': 64,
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
        'generated_tokens': sum(row['generated_tokens'] for row in rows),
        'panel_sha256': barc.digest(args.panel),
        'solutions_sha256': barc.digest(SOLUTIONS),
        'protocol_sha256': barc.digest(args.run_root / 'protocol.json'),
        'records': rows,
    }
    barc.save(args.run_root / 'score.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'records'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'score'))
    parser.add_argument('--panel', type=Path, default=PANEL)
    parser.add_argument('--adapter-path', type=Path)
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    (generate if args.mode == 'generate' else score)(args)
