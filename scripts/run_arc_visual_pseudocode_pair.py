#!/usr/bin/env python3
"""One frozen text or image-assisted pseudocode-to-code arm; no query labels."""
import argparse
import base64
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import eval_opencode_precommit_reconcile_arc2 as protocol
from render_arc_visual_task import render_task


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def analysis_prompt(task):
    # A direct-grid template's trailing "Test output:" cue is inappropriate
    # here: this phase is supposed to deliver a transformation, not a grid.
    parts = [protocol.harness.build_training_user_prompt(task, board_encoding='digits')]
    for index, query in enumerate(task['test']):
        grid = query['input']
        parts += [f'Query {index + 1} input ({len(grid)} rows x {len(grid[0])} columns):',
                  protocol.harness.format_grid_compact(grid, encoding='digits')]
    parts += ['Colors: 0 black, 1 blue, 2 red, 3 green, 4 yellow, 5 gray, '
              '6 magenta, 7 orange, 8 cyan, 9 maroon. '
              'Any attached images depict these same grids; the digits give exact cell values.',
              'Figure out the transformation demonstrated by the training pairs and express it as pseudocode.']
    return '\n\n'.join(parts)


def run_task(tid, task, args, deadline):
    started = time.time()
    root = args.output / tid
    root.mkdir()
    stages = []
    result = {'task_id': tid, 'training_ok': False, 'candidates': None}
    try:
        panels = render_task(task, cell_size=getattr(args, 'cell_size', 16),
                             separate_boards=getattr(args, 'separate_boards', False))
        manifest = []
        urls = []
        for panel in panels:
            manifest.append({k: v for k, v in panel.items() if k != 'png'})
            if args.visual:
                (root / panel['name']).write_bytes(panel['png'])
                urls.append('data:image/png;base64,' + base64.b64encode(panel['png']).decode())
        save(root / 'images.json', {'sent_to_model': args.visual, 'panels': manifest})
        prompt = analysis_prompt(task)
        (root / 'analysis.prompt.txt').write_text(prompt)
        remaining = deadline - time.time()
        if remaining <= 40:
            raise TimeoutError('Insufficient shared budget to start task')
        budget = min(1200, remaining)
        correction_reserve = min(getattr(args, 'correction_timeout', 0), max(0, (budget - 20) / 4))
        host_margin = 20 if correction_reserve else 10
        reserve = min(getattr(args, 'code_timeout', 360), (budget - correction_reserve - host_margin) / 3)
        task_deadline = time.time() + budget
        analysis = protocol._direct_chat_stage(name='pseudocode', prompt=prompt, args=args,
            thinking_budget=getattr(args, 'thinking_budget', 24576), max_tokens=getattr(args, 'analysis_output_limit', 32768), seed=args.seed, timeout_s=budget-reserve-correction_reserve-host_margin,
            image_data_urls=urls)
        stages.append(analysis)
        save(root / 'analysis.json', analysis)
        code_prompt = ('Implement the ARC transformation from these training pairs and fallible prior analysis. '
                       'Return a complete deterministic Python transform(grid) in a Python code fence. '
                       'grid is a list of lists of integers; return a new list of lists of integers. '
                       'Do not use task IDs, complete-grid lookup tables, files, or query answers. '
                       'Do not mutate the input.\n\nTRAINING PAIRS:\n' + json.dumps(task['train'])
                       + '\n\nANALYSIS:\n' + (analysis.get('reasoning') or '')
                       + '\n\nPSEUDOCODE:\n' + (analysis.get('content') or '')
                       + '\n\nReturn only complete Python code defining transform(grid). '
                       'Return a new grid without modifying the input.')
        (root / 'code.prompt.txt').write_text(code_prompt)
        remaining = min(reserve, task_deadline - time.time() - correction_reserve - host_margin)
        if remaining <= 0:
            raise TimeoutError('Code-delivery budget exhausted')
        code = protocol._direct_chat_stage(name='code', prompt=code_prompt, args=args,
            thinking_budget=0, enable_thinking=False, max_tokens=getattr(args, 'code_output_limit', 16384),
            seed=args.seed, timeout_s=remaining)
        stages.append(code)
        save(root / 'code.json', code)
        source = protocol._extract_delivery_python(code.get('content') or '')
        result['source'] = source
        if not source:
            result['error'] = 'No complete transform function delivered'
        else:
            try:
                scratch = root / 'workspace'
                protocol.harness.seed_task_code_workspace(task, scratch, base_url=args.base_url,
                    model_id=args.model_id, include_test_inputs=False, board_encoding='digits')
                (scratch / 'solver.py').write_text(source)
                (scratch / 'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__', str(protocol.ROOT)))
                execution = protocol.execute_task_solver(scratch, bwrap_bin=args.bwrap_bin,
                    sandbox=True, sandbox_network_mode=getattr(args, 'sandbox_network_mode', 'isolated'),
                    proot_bin=getattr(args, 'proot_bin', '/usr/bin/proot'),
                    proot_lib_dir=getattr(args, 'proot_lib_dir', None),
                    sandbox_python_bin=getattr(args, 'sandbox_python_bin', None),
                    test_inputs=[p['input'] for p in task['test']])
                result.update(execution)
            except Exception as exc:
                result['error'] = f'{type(exc).__name__}: {exc}'
        if correction_reserve and not result.get('training_ok'):
            from run_arc_training_feedback_correction import correct, merge_correction
            correction_args = copy.copy(args)
            correction_args.output = root / 'corrections'
            correction_args.output.mkdir()
            correction_args.timeout = correction_reserve
            correction_args.sandbox_network_mode = getattr(args, 'sandbox_network_mode', 'isolated')
            correction_args.proot_bin = getattr(args, 'proot_bin', '/usr/bin/proot')
            correction_args.proot_lib_dir = getattr(args, 'proot_lib_dir', None)
            correction_args.sandbox_python_bin = getattr(args, 'sandbox_python_bin', None)
            result['stages'] = stages
            corrected = correct(tid, task, result, correction_args, task_deadline)
            result = merge_correction(result, corrected)
            stages = result['stages']
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    result.update(seconds=time.time()-started, stages=stages, finished_within_budget=time.time()<=deadline)
    save(root / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--challenges', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--base-urls', help='Comma-separated replica endpoints; assign tasks round-robin')
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--visual', action='store_true')
    parser.add_argument('--stream-stages', action='store_true')
    parser.add_argument('--cell-size', type=int, default=16)
    parser.add_argument('--separate-boards', action='store_true')
    parser.add_argument('--analysis-output-limit', type=int, default=32768)
    parser.add_argument('--thinking-budget', type=int, default=24576)
    parser.add_argument('--code-output-limit', type=int, default=16384)
    parser.add_argument('--code-timeout', type=float, default=360)
    parser.add_argument('--correction-timeout', type=float, default=0)
    parser.add_argument('--seed', type=int, default=20260910)
    parser.add_argument('--concurrency', type=int, default=15)
    parser.add_argument('--started-unix', type=float, required=True)
    parser.add_argument('--budget', type=float, default=1380)
    parser.add_argument('--bwrap-bin', default='/usr/bin/bwrap')
    parser.add_argument('--sandbox-network-mode', choices=['isolated', 'proot'], default='isolated')
    parser.add_argument('--proot-bin', default='/usr/bin/proot')
    parser.add_argument('--proot-lib-dir')
    parser.add_argument('--sandbox-python-bin')
    args = parser.parse_args()
    tasks = json.loads(args.challenges.read_text())
    for task in tasks.values():
        render_task(task)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'settings.json', {**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'challenge_sha256':hashlib.sha256(args.challenges.read_bytes()).hexdigest(),
        'query_outputs_available':False, 'pipeline':('pseudocode_code_training_correction_v3' if args.correction_timeout else 'pseudocode_then_code_no_repair_v2_clean_prompt')})
    records = []
    endpoints = [url.strip() for url in (args.base_urls or args.base_url).split(',') if url.strip()]
    if not endpoints:
        parser.error('At least one model endpoint is required')
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = []
        for index, (tid, task) in enumerate(tasks.items()):
            task_args = copy.copy(args)
            task_args.base_url = endpoints[index % len(endpoints)]
            futures.append(executor.submit(run_task, tid, task, task_args, args.started_unix+args.budget))
        for future in as_completed(futures):
            records.append(future.result())
            save(args.output / 'records.json', {'records': records})
            print(json.dumps({'completed':len(records),'task':records[-1]['task_id'],'training_ok':records[-1]['training_ok']}),flush=True)
    save(args.output / 'CLOCK.json', {'startup_inclusive_seconds':time.time()-args.started_unix})


if __name__ == '__main__':
    main()
