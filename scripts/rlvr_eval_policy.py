"""Explicit evaluation policy; never inherit mutable RL rollout defaults."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

try:
    from .rlvr_harness_contract import validate_scheduler_contract
    from .rlvr_integrity import audit_capture_tools, completed_coverage, require_episode_isolation
except ImportError:
    from rlvr_harness_contract import validate_scheduler_contract
    from rlvr_integrity import audit_capture_tools, completed_coverage, require_episode_isolation


POLICY = {
    'version': 'historical-prompt-explicit-thinking-rescue-v1',
    'system_prompt': 'original SWE',
    'quick_conclusion_addendum': False,
    'training_boards': 'external',
    'query_boards': 'all inputs once, host execution only',
    'compaction': 'default',
    'rescue_thinking': True,
    'rescue_capture_first_candidate': True,
    'separate_training_feedback_repair': True,
    'client_context': 65536,
    'output_limit': 32768,
    'max_unmodified_solver_steps': 6,
    'sampling': {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0,
                 'repetition_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0},
    'historical_difference': 'Rescue thinking stays enabled; candidate capture/repair no longer depends on that flag.',
}


def validate_evaluation_source(source: Path):
    validate_scheduler_contract(source)
    path = source/'scripts/eval_opencode_precommit_reconcile_arc2.py'
    code = path.read_text()
    if 'Work under a small time budget. Form one concrete rule quickly' in code:
        raise ValueError('evaluation source retains the later quick-conclusion prompt addition')
    tree = ast.parse(code)
    entry = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_code_only_task')
    explicit = [kw.value for node in ast.walk(entry) if isinstance(node, ast.Call)
                for kw in node.keywords if kw.arg == 'stop_after_first_nonstub']
    if not any(isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
               and value.func.id == 'rescue_captures_first_candidate' for value in explicit):
        raise ValueError('evaluation still couples first-candidate repair to the thinking flag')
    return {'policy': POLICY, 'evaluator_sha256': hashlib.sha256(code.encode()).hexdigest()}


def evaluation_command(folder: Path, source: Path, entry: Path, python: Path,
                       *, port: int, seconds: float, concurrency: int = 15,
                       model_id: str = 'qwen38-nvfp4', rescue_thinking: bool = True,
                       inline_training_boards: bool = False, second_answer_phase: bool = False):
    if seconds < 60 or concurrency < 1:
        raise ValueError('evaluation requires a positive configured clock of at least one minute')
    command = [str(python), '-u', str(entry), '--single-code-only', '--airv-mode', 'single',
        '--prompt-only-test-inputs', '--board-encoding', 'digits', '--disable-runtime-recovery',
        '--disable-direct-candidates', '--rlm-training-context', '--stage-timeout', 'inf',
        '--deadline-seconds', str(seconds), '--final-buffer-seconds', '10',
        '--task-budget-seconds', str(seconds), '--context-size', '65536', '--output-limit', '32768',
        '--opencode-variant', 'xhigh', '--stop-on-training-pass', '--detailed-training-feedback',
        '--concurrency', str(concurrency), '--autonomous-artifact-contract', '--solver-tool-first',
        '--repeated-observation-guard', '--max-unmodified-solver-steps', '6',
        '--no-write-rescue-timeout', 'inf', '--no-write-rescue-variant', 'xhigh',
        '--no-write-rescue-max-steps', '0', '--rescue-capture-first-candidate',
        '--rlm-compaction-policy', 'default', '--challenges', str(folder/'challenges.json'),
        '--nvarc-submission', str(folder/'empty.json'), '--output', str(folder/'submission.json'),
        '--records-output', str(folder/'records.json'), '--scratch-root', str(folder/'scratch'),
        '--base-url', f'http://127.0.0.1:{port}', '--model-id', model_id,
        '--opencode-bin', '/home/ubuntu/.opencode/bin/opencode', '--bwrap-bin', '/usr/bin/bwrap',
        '--opencode-sandbox', '--sandbox-network-mode', 'isolated']
    if not rescue_thinking:
        command.append('--no-write-rescue-disable-thinking')
    if inline_training_boards:
        command.append('--rlm-inline-training-boards-only')
    if second_answer_phase:
        command += ['--second-answer-phase', '--second-answer-max-seconds', '180',
                    '--second-answer-reserve-fraction', '0.25']
    return command


def audit_evaluation_records(panel, records, *, rescue_thinking=True, inline_training_boards=False):
    coverage = completed_coverage(panel, records)
    if coverage['execution_error_outputs']:
        raise ValueError('evaluation contains infrastructure/configuration worker failures')
    prompts = {}
    for row in records:
        if (row.get('second_answer') or {}).get('infrastructure_error'):
            raise ValueError('second-answer phase contains an infrastructure failure')
        if not row.get('stages'):
            continue
        settings = row.get('settings') or {}
        expected = {'context_size': 65536, 'output_limit': 32768,
                    'max_unmodified_solver_steps': 6, 'prompt_only_test_inputs': True,
                    'rescue_capture_first_candidate': True,
                    'no_write_rescue_disable_thinking': not rescue_thinking}
        for key, value in expected.items():
            if settings.get(key) != value:
                raise ValueError('effective evaluation setting drift: '+key)
        if settings.get('rlm_inline_training_prompt'):
            raise ValueError('unexpected inline training prompt change')
        if bool(settings.get('rlm_inline_training_boards_only')) != inline_training_boards:
            raise ValueError('effective training board presentation differs from the declared arm')
        require_episode_isolation([row])
        prompt = row.get('prompt') or ''
        if 'Work under a small time budget. Form one concrete rule quickly' in prompt:
            raise ValueError('effective prompt retains quick-conclusion addition')
        prompts[row['task_id']] = hashlib.sha256(prompt.encode()).hexdigest()
        workspace = Path(row['workspace'])/'opencode.json'
        if workspace.is_file():
            config = json.loads(workspace.read_text())
            if 'compaction' in config.get('agent', {}):
                raise ValueError('effective compaction differs from the historical default')
    return {'valid': True, 'coverage': coverage, 'task_prompt_sha256': prompts}


def audit_evaluation_capture(root: Path, *, sampling=None):
    sampling = POLICY['sampling'] if sampling is None else sampling
    tools = audit_capture_tools(root)
    completed = incomplete = 0
    identities, system_hashes, tool_hashes = set(), set(), set()
    for folder in sorted(root.glob('*')):
        result_path = folder/'result.json'
        request_path = folder/'forwarded_request.body'
        if not request_path.is_file():
            request_path = folder/'request.body'
        if not result_path.is_file() or not request_path.is_file():
            continue
        try:
            request = json.loads(request_path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(request, dict) or 'messages' not in request:
            continue
        for key, value in sampling.items():
            if request.get(key) != value:
                raise ValueError('captured sampling differs from frozen policy: '+key)
        if request.get('tools') and request.get('chat_template_kwargs') != {'enable_thinking': True, 'reasoning_effort': 'xhigh'}:
            raise ValueError('captured solver request lacks explicit xhigh thinking')
        result = json.loads(result_path.read_text())
        status = result.get('upstream_status')
        if status not in (None, 200):
            raise ValueError(f'evaluation model endpoint returned HTTP {status}')
        if status is None and result.get('error') and not str(result['error']).startswith(('BrokenPipeError:', 'ConnectionResetError:')):
            raise ValueError('evaluation proxy could not complete an upstream request')
        completed += bool(result.get('complete') and status == 200)
        incomplete += not bool(result.get('complete'))
        identities.add(request.get('model'))
        # Initial solver calls have no assistant/tool history. Compaction and
        # helper calls are recorded but do not define the main prompt contract.
        if request.get('tools') and not any(m.get('role') in ('assistant', 'tool') for m in request['messages']):
            system = [m for m in request['messages'] if m.get('role') == 'system']
            system_hashes.add(hashlib.sha256(json.dumps(system, sort_keys=True).encode()).hexdigest())
            tool_hashes.add(hashlib.sha256(json.dumps(request['tools'], sort_keys=True).encode()).hexdigest())
    return {'valid': True, 'complete_model_requests': completed,
            'incomplete_model_requests': incomplete, 'model_ids': sorted(identities),
            'system_prompt_sha256': sorted(system_hashes), 'tool_schema_sha256': sorted(tool_hashes),
            'native_tools': tools}
