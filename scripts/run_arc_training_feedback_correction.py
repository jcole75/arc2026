#!/usr/bin/env python3
"""One frozen correction per training-verifier failure, never query-score feedback."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import eval_opencode_precommit_reconcile_arc2 as protocol
from run_arc_visual_pseudocode_pair import save


def merge_correction(original, correction):
    accepted = bool(correction.get('training_ok') and correction.get('finished_within_budget'))
    result = dict(correction if accepted else original)
    result.update(stages=original.get('stages', []) + correction.get('stages', []),
                  seconds=original.get('seconds', 0) + correction.get('seconds', 0),
                  correction_accepted=accepted, correction_attempt=correction)
    return result


def correction_prompt(task, record):
    return ('Improve this candidate transformation using the training pairs and verifier feedback. '
            'Return a complete Python transform(grid) in a code fence. '
            'grid is a list of lists of integers; return a new list of lists of integers. '
            'Explain the examples with a general rule, without whole-grid lookup tables or task-specific coordinates. '
            'Do not read files or modify the input.\n\nTRAINING PAIRS:\n' + json.dumps(task['train'])
            + '\n\nCANDIDATE CODE:\n' + (record.get('source') or '(No complete code delivered)')
            + '\n\nTRAINING VERIFIER FEEDBACK:\n' + str(record.get('error') or 'Did not pass training verification')
            + '\n\nReturn the complete corrected Python code.')


def correct(tid, task, original, args, deadline):
    root = args.output / tid; root.mkdir()
    started = time.time()
    result = {'task_id': tid, 'training_ok': False, 'candidates': None, 'stages': []}
    try:
        prompt = correction_prompt(task, original)
        (root / 'correction.prompt.txt').write_text(prompt)
        remaining = min(args.timeout, deadline - time.time() - 15)
        if remaining <= 0:
            raise TimeoutError('No correction budget remains')
        stage = protocol._direct_chat_stage(name='training_feedback_correction', prompt=prompt,
            args=args, thinking_budget=4096, max_tokens=8192, seed=args.seed, timeout_s=remaining)
        result['stages'].append(stage)
        source = protocol._extract_delivery_python(stage.get('content') or '')
        result['source'] = source
        if not source:
            raise ValueError('No complete transform delivered')
        scratch = root / 'workspace'
        protocol.harness.seed_task_code_workspace(task, scratch, base_url=args.base_url,
            model_id=args.model_id, include_test_inputs=False)
        (scratch / 'solver.py').write_text(source)
        (scratch / 'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__', str(protocol.ROOT)))
        result.update(protocol.execute_task_solver(scratch, bwrap_bin=args.bwrap_bin, sandbox=True,
            sandbox_network_mode=args.sandbox_network_mode, proot_bin=args.proot_bin,
            proot_lib_dir=args.proot_lib_dir, sandbox_python_bin=args.sandbox_python_bin,
            test_inputs=[p['input'] for p in task['test']]))
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    result['seconds'] = time.time() - started
    result['finished_within_budget'] = time.time() <= deadline
    save(root / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('challenges', 'records', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--base-url', required=True); p.add_argument('--model-id', required=True)
    p.add_argument('--seed', type=int, default=20260911)
    p.add_argument('--stream-stages', action='store_true')
    p.add_argument('--concurrency', type=int, default=15)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--budget', type=float, default=210)
    p.add_argument('--bwrap-bin', default='/usr/bin/bwrap')
    p.add_argument('--sandbox-network-mode', choices=['isolated', 'proot'], default='isolated')
    p.add_argument('--proot-bin', default='/usr/bin/proot'); p.add_argument('--proot-lib-dir')
    p.add_argument('--sandbox-python-bin')
    args = p.parse_args()
    tasks = json.loads(args.challenges.read_text())
    assert all(set(q) == {'input'} for t in tasks.values() for q in t['test'])
    original = {r['task_id']: r for r in json.loads(args.records.read_text())['records']}
    assert set(original) == set(tasks), 'Source arm must be complete before correction'
    args.output.mkdir(parents=True, exist_ok=False)
    selected = [tid for tid, r in original.items() if not r.get('training_ok')]
    save(args.output / 'settings.json', {'selection': 'all and only training-verifier failures',
        'selected': selected, 'source_records': str(args.records), 'query_labels_available': False,
        'thinking_budget': 4096, 'output_limit': 8192, 'timeout': args.timeout, 'budget': args.budget,
        'seed': args.seed, 'model': args.model_id, 'stream_stages': args.stream_stages})
    started = time.time(); corrections = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(correct, tid, tasks[tid], original[tid], args, started + args.budget)
                   for tid in selected]
        for future in as_completed(futures):
            corrections.append(future.result())
            save(args.output / 'corrections.json', {'records': corrections})
            merged = dict(original)
            for r in corrections:
                # Accept only a verifier pass completed inside the frozen budget.
                merged[r['task_id']] = merge_correction(original[r['task_id']], r)
            save(args.output / 'records.json', {'records': list(merged.values())})
            print(json.dumps({'completed': len(corrections), 'training_ok': corrections[-1]['training_ok']}), flush=True)
    if not selected:
        save(args.output / 'records.json', {'records': list(original.values())})
    save(args.output / 'CLOCK.json', {'correction_seconds': time.time() - started})


if __name__ == '__main__':
    main()
