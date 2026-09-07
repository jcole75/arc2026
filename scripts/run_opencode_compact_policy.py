#!/usr/bin/env python3
"""Run compact proposals and at most two repairs with training-only feedback."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib import request
from urllib.parse import urlparse

from opencode_compact_policy import SYSTEM
from generate_opencode_compact_explanations import validate_explanation
from prepare_opencode_compaction_requests import transform_contract, verify_manifest


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def parse_response(payload):
    choice = payload['choices'][0]
    if choice['finish_reason'] != 'stop' or choice['message'].get('tool_calls'):
        raise ValueError('nonterminal response or unexpected tools')
    value = json.loads(choice['message']['content'])
    if set(value) != {'rule','evidence','rejected_alternative','repair_reason','program'}:
        raise ValueError('compact response fields differ')
    program = value.pop('program')
    validate_explanation({'content':json.dumps(value)})
    if not isinstance(program, str):
        raise ValueError('program is not a string')
    transform_contract(program)
    return program, value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('challenges','split','runtime-bundle','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--started-unix', type=float, required=True, help='timestamp taken before server startup/model loading')
    p.add_argument('--replicate', type=int, choices=(0,1), required=True)
    p.add_argument('--budget-seconds', type=int, choices=(900,1200,3600), default=3600)
    p.add_argument('--generation-only', action='store_true', help='Freeze teacher programs without executing query inputs')
    p.add_argument('--text-handoff', type=Path)
    p.add_argument('--panel', choices=('development','confirmation'), default='development')
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('refusing overwrite')
    if urlparse(args.base_url).hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('model endpoint must be host-local')
    now = time.time()
    if not 0 <= now-args.started_unix < args.budget_seconds:
        raise ValueError('invalid or expired global start')
    if args.budget_seconds == 900 and not args.generation_only:
        raise ValueError('short phase is teacher generation only')
    deadline = time.monotonic()+args.budget_seconds-(now-args.started_unix)
    generation_end = deadline-60
    split = json.loads(args.split.read_text())
    tasks = json.loads(args.challenges.read_text())
    panel_ids=split[args.panel+'_ids']
    if set(tasks) != set(panel_ids):
        raise ValueError('expected exact frozen requested panel')
    if any(set(t) != {'train','test'} or any(set(q) != {'input'} for q in t['test']) for t in tasks.values()):
        raise ValueError('unexpected task fields or query labels')
    handoffs = {}
    if args.text_handoff:
        from opencode_text_handoff import load_handoff
        handoffs = load_handoff(args.text_handoff, tasks, args.started_unix)
    runtime_sha = verify_manifest(args.runtime_bundle, allow_python_cache=True)
    sys.path[:0] = [str(args.runtime_bundle), str(args.runtime_bundle/'scripts')]
    import eval_opencode_precommit_reconcile_arc2 as protocol
    from build_opencode_state_action_journal import parse_training_vector
    from src.modules import opencode_arc_runner as harness
    args.output.mkdir(parents=True)
    save(args.output/'run.json', {'model':args.model,'replicate':args.replicate,
        'global_started_unix':args.started_unix,'global_budget_seconds':args.budget_seconds,
        'panel':args.panel,
        'generation_only':args.generation_only,
        'text_handoff_sha256':hashlib.sha256(args.text_handoff.read_bytes()).hexdigest() if args.text_handoff else None,
        'runtime_sha256':runtime_sha,'split_sha256':hashlib.sha256(args.split.read_bytes()).hexdigest(),
        'challenges_sha256':hashlib.sha256(args.challenges.read_bytes()).hexdigest(),
        'policy':'compact JSON, thinking disabled, maximum two repairs',
        'query_feedback':False,'promotion':False})

    def solve(task_id):
        task = tasks[task_id]
        root = args.output/task_id
        root.mkdir()
        prior = 'def transform(grid):\n    raise NotImplementedError("Implement the transformation")\n'
        feedback = {'passed':False,'error':'No proposal yet'}
        candidates = []
        for step in range(3):
            remaining = generation_end-time.monotonic()
            if remaining <= 1:
                break
            directory = root/f'step-{step}'
            directory.mkdir()
            context = {'demonstrations':task['train'],'previous_program':prior,'training_feedback':feedback}
            if task_id in handoffs:
                context['teacher_text_handoff'] = handoffs[task_id]
            body = {'model':args.model,'messages':[{'role':'system','content':SYSTEM},
                    {'role':'user','content':json.dumps(context,ensure_ascii=False,separators=(',',':'))}],
                    'temperature':0.7,'top_p':0.95,'top_k':20,'seed':20260904+args.replicate,
                    'max_tokens':8192,'chat_template_kwargs':{'enable_thinking':False},
                    'response_format':{'type':'json_object'},'stream':False}
            raw = json.dumps(body).encode()
            (directory/'request.body').write_bytes(raw)
            try:
                req = request.Request(args.base_url.rstrip('/')+'/v1/chat/completions',data=raw,
                                      headers={'Content-Type':'application/json'})
                with request.urlopen(req,timeout=max(1,remaining)) as response:
                    reply = response.read()
                (directory/'response.body').write_bytes(reply)
                payload = json.loads(reply)
                if payload.get('model') != args.model:
                    raise ValueError('served model mismatch')
                program, explanation = parse_response(payload)
                (directory/'program.py').write_text(program)
                save(directory/'explanation.json', explanation)
                if time.monotonic() >= generation_end:
                    raise TimeoutError('proposal arrived after generation budget')
                workspace = directory/'workspace'
                workspace.mkdir()
                harness.seed_task_code_workspace({'train':task['train'],'test':[]},workspace,
                    base_url='http://127.0.0.1:1',model_id='none',include_test_inputs=False)
                (workspace/'solver.py').write_text(program)
                (workspace/'atomic_training_score.py').write_text(protocol.ATOMIC_TRAINING_SCORE_SCRIPT)
                command = protocol._run_solver_command(workspace,['/usr/bin/python3','atomic_training_score.py'],
                    bwrap_bin='/usr/bin/bwrap',sandbox=True,sandbox_network_mode='isolated',
                    timeout_s=min(15,max(0.1,generation_end-time.monotonic())))
                reports = [line.split('=',1)[1] for line in command.stdout.splitlines() if line.startswith('ATOMIC_COMMIT_RESULT=')]
                if command.returncode or len(reports) != 1:
                    raise ValueError('missing or ambiguous training result')
                verifier = json.loads(reports[0])
                if verifier['training_only'] is not True or verifier['test_inputs_executed'] is not False:
                    raise ValueError('training verifier contract mismatch')
                save(directory/'verifier.json', verifier)
                prior = program
                clean = verifier['full_pass'] and verifier['input_mutations']==0 and not verifier['errors']
                if not clean and generation_end-time.monotonic() > 0.1:
                    (workspace/'tests.py').write_text(protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__',str(args.runtime_bundle)))
                    detailed = protocol._run_solver_command(workspace,['/usr/bin/python3','tests.py'],
                        bwrap_bin='/usr/bin/bwrap',sandbox=True,sandbox_network_mode='isolated',
                        timeout_s=min(15,max(0.1,generation_end-time.monotonic())))
                    feedback = parse_training_vector(detailed.stdout,detailed.stderr,
                        returncode=detailed.returncode,pair_count=len(task['train']))
                    save(directory/'learner_feedback.json',feedback)
                record = {'step':step,'full_training_pass':bool(clean),
                          'observed_unix':time.time(),'program_sha256':hashlib.sha256(program.encode()).hexdigest()}
                candidates.append(record)
                save(directory/'candidate.json', record)
                if clean:
                    break
            except Exception as exc:
                feedback = {'passed':False,'error':f'{type(exc).__name__}: {exc}'}
                save(directory/'error.json', feedback)
        save(root/'candidates.json', candidates)
        return task_id, candidates

    with ThreadPoolExecutor(max_workers=4) as pool:
        candidates = dict(pool.map(solve, panel_ids))
    save(args.output/'GENERATION_FROZEN.json', {'unix':time.time(),'candidate_records':candidates})
    if args.generation_only:
        save(args.output/'COMPLETE.json', {'status':'TEACHER_GENERATION_FROZEN_NO_QUERY_EXECUTION',
            'global_started_unix':args.started_unix,'completed_unix':time.time(),
            'global_deadline_unix':args.started_unix+args.budget_seconds,
            'query_labels_read':False,'query_inputs_executed':False,'promotion':False})
        return
    # All model conversations have ended before host-only query execution.
    submission = {task:[{'attempt_1':[], 'attempt_2':[]} for q in tasks[task]['test']] for task in tasks}
    deliveries = []
    for task_id in panel_ids:
        for candidate in candidates[task_id]:
            if not candidate['full_training_pass'] or deadline-time.monotonic() <= 0.1:
                continue
            directory = args.output/task_id/f"step-{candidate['step']}"
            workspace = directory/'workspace'
            # Restore the exact frozen code before exposing any query inputs.
            program = (directory/'program.py').read_text()
            if hashlib.sha256(program.encode()).hexdigest() != candidate['program_sha256']:
                raise ValueError('frozen program changed')
            (workspace/'solver.py').write_text(program)
            save(workspace/'host_query_inputs.json', [q['input'] for q in tasks[task_id]['test']])
            runner = ('import copy,json\nfrom pathlib import Path\nfrom solver import transform\n'
                'values=[]\n'
                'for grid in json.loads(Path("host_query_inputs.json").read_text()):\n'
                ' original=copy.deepcopy(grid)\n'
                ' try:\n'
                '  value=transform(grid)\n'
                '  value=value.tolist() if hasattr(value,"tolist") else value\n'
                '  values.append(value if grid==original else None)\n'
                ' except Exception:\n'
                '  values.append(None)\n'
                'print("HOST_QUERY_RESULT="+json.dumps(values))\n')
            try:
                result = protocol._run_solver_command(workspace,['/usr/bin/python3','-c',runner],
                    bwrap_bin='/usr/bin/bwrap',sandbox=True,sandbox_network_mode='isolated',
                    timeout_s=min(15,max(0.1,deadline-time.monotonic())))
            except Exception as exc:
                save(directory/'host_query_error.json',{'error':f'{type(exc).__name__}: {exc}',
                     'observed_unix':time.time()})
                continue
            encoded = [line.split('=',1)[1] for line in result.stdout.splitlines() if line.startswith('HOST_QUERY_RESULT=')]
            outputs = None
            if result.returncode == 0 and len(encoded) == 1:
                try:
                    parsed = json.loads(encoded[0])
                    if isinstance(parsed,list) and len(parsed)==len(tasks[task_id]['test']):
                        outputs = parsed
                except json.JSONDecodeError:
                    pass
            in_budget = time.monotonic() < deadline
            save(directory/'host_query_result.json', {'outputs':outputs,'in_global_budget':in_budget,
                'returncode':result.returncode,'observed_unix':time.time()})
            if outputs is not None and in_budget:
                proposed = copy.deepcopy(submission)
                for row, grid in zip(proposed[task_id], outputs):
                    if protocol.valid_grid(grid):
                        if not row['attempt_1']:
                            row['attempt_1'] = grid
                        elif grid != row['attempt_1'] and not row['attempt_2']:
                            row['attempt_2'] = grid
                snapshot = directory/'submission_snapshot.json'
                save(snapshot, proposed)
                observed = time.time()
                if time.monotonic() < deadline:
                    submission = proposed
                    deliveries.append({'task_id':task_id,'step':candidate['step'],'observed_unix':observed,
                        'snapshot':str(snapshot.relative_to(args.output)),
                        'submission_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest()})
    save(args.output/'submission.json', submission)
    save(args.output/'COMPLETE.json', {'status':'GENERATED_AND_HOST_FINALIZED_NOT_SCORED',
        'global_started_unix':args.started_unix,'completed_unix':time.time(),
        'global_deadline_unix':args.started_unix+args.budget_seconds,'deliveries':deliveries,
        'query_labels_read':False,'promotion':False})


if __name__ == '__main__':
    main()
