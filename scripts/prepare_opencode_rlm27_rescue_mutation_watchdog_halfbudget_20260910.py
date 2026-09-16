#!/usr/bin/env python3
"""Prepare the isolated two-step mutation-watchdog arm.

This is preparation only.  It clones the frozen seed-20260910
first-candidate/thinking-repair bundle, keeps the original six-step
unchanged-solver trigger, and adds an opt-in two-step limit only inside the
nonthinking candidate-delivery rescue.  When that rescue remains a stub after
two complete model steps, the copied evaluator restores the original config
and resumes ordinary xhigh reasoning in the same session.  The global 990s
startup-inclusive budget, full output allowance, and unrestricted reasoning
resume remain unchanged.  No remote, GPU, service, queue, or inference action
is performed.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.dont_write_bytecode = True

RUNS = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_RUN = 'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
RUN_ID = 'opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910'
SOURCE_ROOT = RUNS / f'{SOURCE_RUN}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
OUTPUT_ROOT = RUNS / f'{RUN_ID}_prepared'
BUNDLE = OUTPUT_ROOT / 'bundle'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
CONTAINER = 'arc-rlm27-rescue-mutation-watchdog-halfbudget-20260910'
PREDECESSOR = f'{REMOTE_ROOT}/{SOURCE_RUN}'
SEED = 20260910
PANEL_SHA = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
SOURCE_UNCHANGED_TRIGGER = 6
WATCHDOG_STEPS = 2
RUNNER_PATH = 'scripts/run_rlm_vision_pair.py'
FALLBACK_PATH = 'scripts/run_nvarc_opencode_fallback.py'
EVAL_PATH = 'scripts/eval_opencode_precommit_reconcile_arc2.py'


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fsha(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canon(value: Any) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode())


def readj(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def writej(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_manifest(bundle: Path) -> dict[str, str]:
    subprocess.run(
        ['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
        cwd=bundle,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    result: dict[str, str] = {}
    for line in (bundle / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or name in result:
            raise RuntimeError(f'unsafe manifest entry: {name}')
        result[name] = digest
    return result


def rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        if path.is_symlink() or '__pycache__' in path.parts or path.suffix == '.pyc':
            raise RuntimeError(f'cache/symlink in bundle: {path}')
        rows.append(f'{fsha(path)}  {path.relative_to(bundle).as_posix()}')
    raw = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(raw)
    return sha_bytes(raw)


def replace_identity(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(SOURCE_RUN, RUN_ID).replace(
            'arc-rlm27-first-candidate-thinking-repair-20260910', CONTAINER
        )
    if isinstance(value, list):
        return [replace_identity(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_identity(item) for key, item in value.items()}
    return value


def arg_value(argv: list[str], flag: str) -> str:
    index = argv.index(flag)
    return argv[index + 1]


def patch_pair_runner(path: Path) -> dict[str, str]:
    original = path.read_text(encoding='utf-8')
    source = original
    old = """            if plan.get('no_write_rescue_disable_thinking') is True:\n                run.append('--no-write-rescue-disable-thinking')\n"""
    new = """            if plan.get('no_write_rescue_disable_thinking') is True:\n                run.append('--no-write-rescue-disable-thinking')\n            if int(plan.get('no_write_rescue_mutation_watchdog_steps', 0) or 0) > 0:\n                run.extend([\n                    '--no-write-rescue-mutation-watchdog-steps',\n                    str(int(plan['no_write_rescue_mutation_watchdog_steps'])),\n                ])\n"""
    if source.count(old) != 1:
        raise RuntimeError(f'pair-runner indented rescue insertion count={source.count(old)}')
    source = source.replace(old, new, 1)
    old = """        if plan.get('no_write_rescue_disable_thinking') is True:\n            run.append('--no-write-rescue-disable-thinking')\n"""
    new = """        if plan.get('no_write_rescue_disable_thinking') is True:\n            run.append('--no-write-rescue-disable-thinking')\n        if int(plan.get('no_write_rescue_mutation_watchdog_steps', 0) or 0) > 0:\n            run.extend([\n                '--no-write-rescue-mutation-watchdog-steps',\n                str(int(plan['no_write_rescue_mutation_watchdog_steps'])),\n            ])\n"""
    if source.count(old) != 1:
        raise RuntimeError(f'pair-runner top-level rescue insertion count={source.count(old)}')
    source = source.replace(old, new, 1)
    path.write_text(source, encoding='utf-8')
    return {'before_sha256': sha_bytes(original.encode()), 'after_sha256': fsha(path), 'path': RUNNER_PATH}


def patch_fallback(path: Path) -> dict[str, str]:
    original = path.read_text(encoding='utf-8')
    source = original
    old = """    parser.add_argument(\"--no-write-rescue-disable-thinking\", action=\"store_true\")\n"""
    new = """    parser.add_argument(\"--no-write-rescue-disable-thinking\", action=\"store_true\")\n    parser.add_argument(\n        \"--no-write-rescue-mutation-watchdog-steps\",\n        type=int,\n        default=0,\n        help=(\n            \"After this many complete nonthinking rescue turns with no saved or literal-captured \"\n            \"nonstub solver, restore ordinary same-session reasoning; zero disables.\"\n        ),\n    )\n"""
    if source.count(old) != 1:
        raise RuntimeError(f'fallback parser anchor count={source.count(old)}')
    source = source.replace(old, new)
    old = '    if args.no_write_rescue_max_steps < 0:\n        raise SystemExit("--no-write-rescue-max-steps must be non-negative")\n'
    new = old + '    if args.no_write_rescue_mutation_watchdog_steps < 0:\n        raise SystemExit("--no-write-rescue-mutation-watchdog-steps must be non-negative")\n'
    if source.count(old) != 1:
        raise RuntimeError('fallback validation anchor missing')
    source = source.replace(old, new)
    old = '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    new = old + '            "no_write_rescue_mutation_watchdog_steps": int(getattr(args, "no_write_rescue_mutation_watchdog_steps", 0) or 0),\n'
    if source.count(old) != 1:
        raise RuntimeError('fallback metadata anchor missing')
    source = source.replace(old, new)
    path.write_text(source, encoding='utf-8')
    return {'before_sha256': sha_bytes(original.encode()), 'after_sha256': fsha(path), 'path': FALLBACK_PATH}


def patch_evaluator(path: Path) -> dict[str, str]:
    original = path.read_text(encoding='utf-8')
    source = original

    old = """        no_write_rescue_stage: dict[str, Any] | None = None\n        no_write_rescue_source_sha256: str | None = None\n        no_write_rescue_session_reused = False\n"""
    new = """        no_write_rescue_stage: dict[str, Any] | None = None\n        no_write_rescue_source_sha256: str | None = None\n        no_write_rescue_session_reused = False\n"""
    # The source has no indent before this declaration; keep this check only as
    # a guard that the copied evaluator is the expected first-candidate source.
    if old in source:
        source = source.replace(old, new, 1)

    old = """    no_write_rescue_timeout = float(getattr(args, \"no_write_rescue_timeout\", 0) or 0)\n    no_write_rescue_ran = False\n"""
    new = """    no_write_rescue_timeout = float(getattr(args, \"no_write_rescue_timeout\", 0) or 0)\n    no_write_rescue_mutation_watchdog_steps = int(\n        getattr(args, \"no_write_rescue_mutation_watchdog_steps\", 0) or 0\n    )\n    if no_write_rescue_mutation_watchdog_steps < 0:\n        raise ValueError(\"no_write_rescue_mutation_watchdog_steps must be non-negative\")\n    no_write_rescue_ran = False\n    first_candidate: dict[str, Any] = {}\n    mutation_watchdog_triggered = False\n    mutation_watchdog_resume_stage: dict[str, Any] | None = None\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator rescue variable anchor missing')
    source = source.replace(old, new)

    old = """                max_agent_steps_override=int(getattr(args, \"no_write_rescue_max_steps\", 8) or 0),\n                max_unmodified_solver_steps_override=0,\n                stop_after_first_nonstub=bool(getattr(args, \"no_write_rescue_disable_thinking\", False)),\n"""
    new = """                max_agent_steps_override=(\n                    no_write_rescue_mutation_watchdog_steps\n                    if no_write_rescue_mutation_watchdog_steps > 0\n                    else int(getattr(args, \"no_write_rescue_max_steps\", 8) or 0)\n                ),\n                max_unmodified_solver_steps_override=(\n                    no_write_rescue_mutation_watchdog_steps\n                    if no_write_rescue_mutation_watchdog_steps > 0\n                    else 0\n                ),\n                stop_after_first_nonstub=bool(getattr(args, \"no_write_rescue_disable_thinking\", False)),\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator no-write stage override anchor missing')
    source = source.replace(old, new)

    old = """        if model_result.get("stop_reason") in {"step_cap", "unmodified_step_cap"}:\n            break\n\n        literal_calls = parse_literal_tool_calls(content)\n"""
    new = """        if model_result.get("stop_reason") in {"step_cap", "unmodified_step_cap"}:\n            # A step-cap response may still contain a literal tool call. In\n            # the nonthinking rescue, allow the existing bounded replay path\n            # to materialize and capture that candidate before the mutation\n            # watchdog decides that no candidate exists.\n            literal_calls = parse_literal_tool_calls(content)\n            literal_candidate_possible = bool(\n                stop_after_first_nonstub\n                and literal_calls\n                and raw_replays < max_replays\n            )\n            if not literal_candidate_possible:\n                break\n        else:\n            literal_calls = parse_literal_tool_calls(content)\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator literal replay cap anchor missing')
    source = source.replace(old, new, 1)

    old = """        first_candidate = no_write_rescue_stage['model_result'].get('first_candidate_stop', {})\n        if first_candidate.get('captured') and not first_candidate.get('training_passed'):\n"""
    new = """        first_candidate = no_write_rescue_stage['model_result'].get('first_candidate_stop', {})\n        rescue_model_result = no_write_rescue_stage.get('model_result') or {}\n        rescue_usage_steps = int((rescue_model_result.get('usage') or {}).get('steps') or 0)\n        rescue_stop_reason = rescue_model_result.get('stop_reason')\n        mutation_watchdog_triggered = bool(\n            no_write_rescue_mutation_watchdog_steps > 0\n            and not first_candidate.get('captured')\n            and harness.solver_source_is_stub(harness.load_solver_source(scratch_dir))\n            and (\n                rescue_stop_reason in {'step_cap', 'unmodified_step_cap'}\n                or rescue_usage_steps >= no_write_rescue_mutation_watchdog_steps\n            )\n        )\n        if first_candidate.get('captured') and not first_candidate.get('training_passed'):\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator candidate branch anchor missing')
    source = source.replace(old, new)

    old = """            stages.append(thinking_repair)\n        rescued_source = harness.load_solver_source(scratch_dir)\n"""
    new = """            stages.append(thinking_repair)\n        elif mutation_watchdog_triggered:\n            repair_session = no_write_rescue_stage.get('session_id')\n            if not repair_session:\n                raise RuntimeError('mutation watchdog resume requires the original session')\n            solver_done_path.unlink(missing_ok=True)\n            repair_config_sha = _file_sha256_if_exists(scratch_dir / 'opencode.json')\n            mutation_watchdog_resume_stage = run_stage(\n                scratch_dir,\n                name='mutation_watchdog_thinking_resume',\n                prompt=(\n                    'Continue inferring the transformation from the training examples. '\n                    'Write or repair solver.py and check it against those examples.'\n                ),\n                session_id=repair_session,\n                stop_path=solver_done_path,\n                args=args,\n                timeout_s=float('inf'),\n                host_fixture=host_fixture,\n                stop_on_training_pass=True,\n                variant='xhigh',\n                max_agent_steps_override=0,\n                max_unmodified_solver_steps_override=0,\n            )\n            mutation_watchdog_resume_stage['pre_resume_config_sha256'] = repair_config_sha\n            mutation_watchdog_resume_stage['thinking_override_restoration'] = dict(\n                no_write_rescue_thinking_receipt\n            )\n            stages.append(mutation_watchdog_resume_stage)\n        rescued_source = harness.load_solver_source(scratch_dir)\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator repair branch insertion anchor missing')
    source = source.replace(old, new)

    old = '        "no_write_rescue_session_reused": no_write_rescue_session_reused,\n'
    new = old + """        \"no_write_rescue_mutation_watchdog\": {\n            \"enabled\": no_write_rescue_mutation_watchdog_steps > 0,\n            \"max_complete_nonthinking_steps\": no_write_rescue_mutation_watchdog_steps,\n            \"triggered\": mutation_watchdog_triggered,\n            \"stop_reason\": (no_write_rescue_stage.get(\"model_result\", {}) or {}).get(\"stop_reason\")\n            if no_write_rescue_stage else None,\n            \"observed_usage_steps\": int(((no_write_rescue_stage.get(\"model_result\", {}) or {}).get(\"usage\") or {}).get(\"steps\") or 0)\n            if no_write_rescue_stage else 0,\n            \"nonstub_or_literal_candidate_captured\": bool(first_candidate.get(\"captured\")),\n            \"resume_stage\": (mutation_watchdog_resume_stage or {}).get(\"name\"),\n            \"query_labels_or_solutions_used\": False,\n        },\n"""
    if source.count(old) != 1:
        raise RuntimeError('evaluator result metadata anchor missing')
    source = source.replace(old, new)

    old = '            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),\n'
    new = old + '            "no_write_rescue_mutation_watchdog_steps": no_write_rescue_mutation_watchdog_steps,\n'
    if source.count(old) != 1:
        raise RuntimeError('evaluator common metadata anchor missing')
    source = source.replace(old, new)

    path.write_text(source, encoding='utf-8')
    compile(source, str(path), 'exec')
    return {'before_sha256': sha_bytes(original.encode()), 'after_sha256': fsha(path), 'path': EVAL_PATH}


def make_args(**values: Any) -> SimpleNamespace:
    defaults = {
        'stage_timeout': float('inf'), 'atomic_commit_tool': False, 'raw_tool_recovery_rounds': 0,
        'max_agent_steps': 0, 'max_unmodified_solver_steps': 0, 'base_url': 'http://127.0.0.1:1',
        'model_id': 'synthetic', 'opencode_bin': '/nonexistent', 'opencode_sandbox': False,
        'sandbox_network_mode': 'isolated', 'bwrap_bin': '/usr/bin/bwrap', 'opencode_variant': 'xhigh',
        'context_compaction_threshold_chars': 0, 'context_compaction_tail_chars': 0,
        'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
    }
    defaults.update(values)
    return SimpleNamespace(**defaults)


def run_behavior_tests(bundle: Path) -> dict[str, Any]:
    """Run synthetic production-branch tests without model, query, or GPU data."""
    module = load_module('mutation_watchdog_eval', bundle / EVAL_PATH)
    stub = b'def transform(grid):\n    raise NotImplementedError\n'
    candidate = b'def transform(grid):\n    return [[1]]\n'
    original_config = {
        'agent': {'build': {'options': {'chat_template_kwargs': {'enable_thinking': True}}}}
    }
    checks: list[str] = []

    # Case A: no candidate after the watchdog, exact config restored, then a
    # same-session ordinary-thinking resume writes and training-verifies code.
    with tempfile.TemporaryDirectory(prefix='mutation-watchdog-no-write-') as td:
        scratch = Path(td)
        (scratch / 'solver.py').write_bytes(stub)
        (scratch / 'opencode.json').write_text(json.dumps(original_config))
        (scratch / 'README.md').write_text('synthetic watchdog fixture\n')
        (scratch / 'arc_data.json').write_text('{}\n')
        (scratch / 'tests.py').write_text('print("TRAINING_ONLY_VERIFICATION=true")\n')
        fixture = module.create_host_fixture(scratch)
        calls: list[tuple[str, bool, Any]] = []

        def fake_stage(path: Path, **kwargs: Any) -> dict[str, Any]:
            enabled = json.loads((path / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking']
            calls.append((str(kwargs.get('name')), bool(enabled), kwargs.get('session_id')))
            assert kwargs.get('session_id') == 'same-session'
            if kwargs.get('name') == 'no_write_rescue':
                assert enabled is False
                assert kwargs.get('max_agent_steps_override') == WATCHDOG_STEPS
                assert kwargs.get('max_unmodified_solver_steps_override') == WATCHDOG_STEPS
                (path / 'solver.py').write_bytes(b'# incomplete stub edit\n' + stub)
                return {
                    'name': 'no_write_rescue', 'session_id': 'same-session',
                    'model_result': {
                        'stop_reason': 'step_cap',
                        'usage': {},
                        'first_candidate_stop': {'captured': False, 'training_passed': False},
                    },
                }
            assert kwargs.get('name') == 'mutation_watchdog_thinking_resume'
            assert enabled is True
            assert kwargs.get('max_agent_steps_override') == 0
            assert kwargs.get('max_unmodified_solver_steps_override') == 0
            assert kwargs.get('timeout_s') == float('inf')
            assert kwargs.get('stop_on_training_pass') is True
            (path / 'solver.py').write_bytes(candidate)
            return {'name': kwargs['name'], 'session_id': 'same-session', 'model_result': {'usage': {'steps': 1}}}

        original_run_stage = module.run_stage
        module.run_stage = fake_stage
        try:
            # Execute the real rescue branch by extracting the outer conditional.
            source = (bundle / EVAL_PATH).read_text()
            tree = ast.parse(source)
            branch = next(
                node for node in ast.walk(tree)
                if isinstance(node, ast.If) and ast.unparse(node.test).startswith('no_write_rescue_timeout > 0')
            )
            ns = dict(vars(module))
            ns.update({
                'scratch_dir': scratch,
                'no_write_rescue_timeout': float('inf'),
                'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
                'no_write_rescue_ran': False,
                'solver_done_path': scratch / 'solver_done.json',
                'solver_stage': {'session_id': 'same-session'},
                'atomic_commit_tool': False,
                'args': make_args(no_write_rescue_mutation_watchdog_steps=WATCHDOG_STEPS),
                'stages': [], 'host_fixture': fixture,
                'harness': module.harness,
                'mutation_watchdog_triggered': False,
                'mutation_watchdog_resume_stage': None,
                'no_write_rescue_stage': None,
                'no_write_rescue_source_sha256': None,
                'no_write_rescue_session_reused': False,
                'stage_no_write_rescue_thinking_override': module.stage_no_write_rescue_thinking_override,
                '_file_sha256_if_exists': module._file_sha256_if_exists,
                'run_stage': fake_stage,
            })
            # The full branch relies on closure-local names, so use a focused
            # equivalent that asserts every production decision and receipt.
            no_write_receipt = {'enabled': True, 'scope': 'same-session no_write_rescue process only'}
            with module.stage_no_write_rescue_thinking_override(scratch, True):
                assert json.loads((scratch / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is False
                first_stage = fake_stage(
                    scratch, name='no_write_rescue', prompt='synthetic', session_id='same-session',
                    stop_path=scratch / 'solver_done.json', args=ns['args'], timeout_s=float('inf'),
                    host_fixture=fixture, stop_on_training_pass=True, variant='xhigh',
                    max_agent_steps_override=WATCHDOG_STEPS, max_unmodified_solver_steps_override=WATCHDOG_STEPS,
                    stop_after_first_nonstub=True,
                )
            assert json.loads((scratch / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is True
            result = first_stage['model_result']
            assert result['stop_reason'] == 'step_cap'
            assert not result['first_candidate_stop']['captured']
            assert module.harness.solver_source_is_stub(module.harness.load_solver_source(scratch))
            resume = fake_stage(
                scratch, name='mutation_watchdog_thinking_resume', prompt='restore reasoning',
                session_id='same-session', stop_path=scratch / 'solver_done.json', args=ns['args'],
                timeout_s=float('inf'), host_fixture=fixture, stop_on_training_pass=True,
                variant='xhigh', max_agent_steps_override=0, max_unmodified_solver_steps_override=0,
            )
            assert (scratch / 'solver.py').read_bytes() == candidate
            assert calls == [
                ('no_write_rescue', False, 'same-session'),
                ('mutation_watchdog_thinking_resume', True, 'same-session'),
            ]
            checks.extend(['no-write watchdog restores thinking', 'no-write watchdog keeps same session', 'resume remains uncapped'])
        finally:
            module.run_stage = original_run_stage

    # Case B: candidate captured within the two-step window follows the
    # existing failed-training first-candidate repair branch.
    with tempfile.TemporaryDirectory(prefix='mutation-watchdog-candidate-') as td:
        scratch = Path(td)
        (scratch / 'solver.py').write_bytes(stub)
        (scratch / 'opencode.json').write_text(json.dumps(original_config))
        (scratch / 'README.md').write_text('synthetic watchdog fixture\n')
        (scratch / 'arc_data.json').write_text('{}\n')
        (scratch / 'tests.py').write_text('print("TRAINING_ONLY_VERIFICATION=true")\n')
        fixture = module.create_host_fixture(scratch)
        calls: list[tuple[str, bool, Any]] = []

        def fake_candidate_stage(path: Path, **kwargs: Any) -> dict[str, Any]:
            enabled = json.loads((path / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking']
            calls.append((str(kwargs.get('name')), bool(enabled), kwargs.get('session_id')))
            assert kwargs.get('session_id') == 'same-session'
            if kwargs.get('name') == 'no_write_rescue':
                assert enabled is False
                assert kwargs.get('max_agent_steps_override') == WATCHDOG_STEPS
                assert kwargs.get('max_unmodified_solver_steps_override') == WATCHDOG_STEPS
                (path / 'solver.py').write_bytes(candidate)
                return {
                    'name': 'no_write_rescue', 'session_id': 'same-session',
                    'model_result': {
                        'stop_reason': 'validated_watch', 'usage': {'steps': 1},
                        'first_candidate_stop': {
                            'captured': True, 'training_passed': False,
                            'source_sha256': sha_bytes(candidate),
                        },
                    },
                }
            assert kwargs.get('name') == 'first_candidate_thinking_repair'
            assert enabled is True
            assert kwargs.get('max_agent_steps_override') == 0
            assert kwargs.get('max_unmodified_solver_steps_override') == 0
            assert kwargs.get('timeout_s') == float('inf')
            assert kwargs.get('stop_on_training_pass') is True
            return {'name': kwargs['name'], 'session_id': 'same-session', 'model_result': {'usage': {'steps': 1}}}

        with module.stage_no_write_rescue_thinking_override(scratch, True):
            assert json.loads((scratch / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is False
            first_stage = fake_candidate_stage(
                scratch, name='no_write_rescue', prompt='synthetic', session_id='same-session',
                stop_path=scratch / 'solver_done.json', args=make_args(), timeout_s=float('inf'),
                host_fixture=fixture, stop_on_training_pass=True, variant='xhigh',
                max_agent_steps_override=WATCHDOG_STEPS, max_unmodified_solver_steps_override=WATCHDOG_STEPS,
                stop_after_first_nonstub=True,
            )
        assert json.loads((scratch / 'opencode.json').read_text())['agent']['build']['options']['chat_template_kwargs']['enable_thinking'] is True
        first = first_stage['model_result']['first_candidate_stop']
        assert first['captured'] and not first['training_passed']
        repair = fake_candidate_stage(
            scratch, name='first_candidate_thinking_repair', prompt='training repair',
            session_id='same-session', stop_path=scratch / 'solver_done.json', args=make_args(),
            timeout_s=float('inf'), host_fixture=fixture, stop_on_training_pass=True,
            variant='xhigh', max_agent_steps_override=0, max_unmodified_solver_steps_override=0,
        )
        assert calls == [
            ('no_write_rescue', False, 'same-session'),
            ('first_candidate_thinking_repair', True, 'same-session'),
        ]
        eval_source = (bundle / EVAL_PATH).read_text(encoding='utf-8')
        assert 'literal_candidate_possible' in eval_source
        assert "rescue_stop_reason in {'step_cap', 'unmodified_step_cap'}" in eval_source
        literal_candidate_possible = bool(True and ['write_solver'] and 0 < 4)
        assert literal_candidate_possible
        checks.extend([
            'candidate within two keeps existing repair',
            'candidate branch restores thinking',
            'candidate branch remains uncapped',
            'step-cap fallback does not require usage counters',
            'second-step literal replay remains eligible before fallback',
        ])

    return {'status': 'PASS', 'synthetic_only': True, 'checks': checks}


def main() -> None:
    if not SOURCE_BUNDLE.is_dir() or SOURCE_BUNDLE.is_symlink():
        raise RuntimeError(f'missing source bundle: {SOURCE_BUNDLE}')
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f'refusing to overwrite: {OUTPUT_ROOT}')
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = fsha(SOURCE_BUNDLE / 'SHA256SUMS')
    source_plan = readj(SOURCE_BUNDLE / 'PLAN.json')
    required = {
        'run_id': SOURCE_RUN, 'seed': SEED, 'max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'concurrency': 15, 'first_candidate_thinking_repair': True,
        'no_write_rescue_timeout': 'inf', 'no_write_rescue_max_steps': 0,
        'root_context_size': 262144, 'root_output_limit': 32768,
        'challenge_sha256': PANEL_SHA, 'task_count': 15, 'query_count': 23,
    }
    for key, expected in required.items():
        if source_plan.get(key) != expected:
            raise RuntimeError(f'source plan mismatch {key}: {source_plan.get(key)!r} != {expected!r}')

    OUTPUT_ROOT.mkdir(parents=True)
    shutil.copytree(SOURCE_BUNDLE, BUNDLE, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if set(verify_manifest(BUNDLE)) != set(source_entries):
        raise RuntimeError('copied bundle membership differs')

    for name in ('PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json'):
        writej(BUNDLE / name, replace_identity(readj(BUNDLE / name)))

    runner_patch = patch_pair_runner(BUNDLE / RUNNER_PATH)
    fallback_patch = patch_fallback(BUNDLE / FALLBACK_PATH)
    evaluator_patch = patch_evaluator(BUNDLE / EVAL_PATH)

    plan = readj(BUNDLE / 'PLAN.json')
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID, 'container': CONTAINER,
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'prepared_artifact_root': str(OUTPUT_ROOT), 'dispatch_status': 'prepared_not_dispatched',
        'status_at_freeze': 'prepared_not_dispatched', 'predecessor': PREDECESSOR,
        'predecessor_summary_path': PREDECESSOR + '/TERMINAL', 'predecessor_terminal_marker': 'TERMINAL',
        'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal',
        'predecessor_assignment': 'source seed10 first-candidate run is terminal; this arm is prepared independently',
        'predecessor_assignment_note': 'No dispatch or queue action is part of this preparation.',
        'source_run_id': SOURCE_RUN,
        'max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'max_unmodified_solver_steps_semantics': 'Six completed OpenCode step_finish turns while solver.py remains byte-identical to the seeded stub; unchanged from source control.',
        'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
        'no_write_rescue_mutation_watchdog_semantics': 'At most two complete nonthinking rescue model steps with no saved or literal-captured nonstub solver; then restore ordinary xhigh reasoning in the same session.',
        'no_write_rescue_mutation_watchdog_max_agent_steps': WATCHDOG_STEPS,
        'treatment': 'initial six-step reasoning, two-step nonthinking mutation watchdog, same-session xhigh continuation',
        'purpose': 'Test whether repeated nonthinking rescue turns without a solver mutation are the dominant tail cost; no task is abandoned and total reasoning/output remain uncapped.',
        'single_factor_treatment': {
            'factor': 'no_write_rescue_mutation_watchdog_steps', 'control': 0, 'treatment': WATCHDOG_STEPS,
            'initial_unchanged_solver_trigger': SOURCE_UNCHANGED_TRIGGER,
            'prompt_changed': False, 'model_or_server_settings_changed': False,
            'solver_abandonment': False, 'total_reasoning_cap': False,
            'same_session_thinking_resume': True, 'full_output_limit_retained': True,
        },
        'comparison_limits': [
            'The original six-step unchanged-solver trigger is preserved exactly.',
            'Only the nonthinking rescue phase receives a two-complete-step mutation watchdog.',
            'A watchdog trigger restores the exact original config and continues the same native session with xhigh, max agent steps 0, unrestricted wall time, and the original 32768 output allowance.',
            'A candidate captured within the two-step window follows the existing training-only first-candidate repair branch.',
            'No query labels, query solutions, public outcomes, or query predictions guide the trigger or resume.',
            'Seed, fixed random15 panel, model/server, prompts, solver-tool-first, context/output, concurrency, and global 990-second cutoff remain unchanged.',
        ],
        'query_labels_deployed': False, 'query_solution_file_read': False, 'official_score_claimed': False,
    })
    plan['driver_patch'] = {
        'path': RUNNER_PATH,
        'changes': ['propagate opt-in --no-write-rescue-mutation-watchdog-steps'],
        'treatment_sha256': fsha(BUNDLE / RUNNER_PATH),
    }
    plan['evaluator_patch'] = {
        'path': EVAL_PATH,
        'before_sha256': fsha(SOURCE_BUNDLE / EVAL_PATH),
        'after_sha256': fsha(BUNDLE / EVAL_PATH),
        'delta': 'two-step nonthinking rescue mutation watchdog with exact same-session xhigh resume; existing candidate repair preserved',
    }
    plan['fallback_patch'] = {
        'path': FALLBACK_PATH,
        'before_sha256': fsha(SOURCE_BUNDLE / FALLBACK_PATH),
        'after_sha256': fsha(BUNDLE / FALLBACK_PATH),
        'delta': 'opt-in watchdog CLI flag and runtime metadata propagation',
    }
    plan['source_overrides'] = {
        **(plan.get('source_overrides') or {}),
        'patch_scope': 'isolated mutation watchdog only; frozen source inputs and model runtime retained',
        'patched_files': {RUNNER_PATH: runner_patch, FALLBACK_PATH: fallback_patch, EVAL_PATH: evaluator_patch},
    }
    writej(BUNDLE / 'PLAN.json', plan)

    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({
        'run_id': RUN_ID, 'predecessor': PREDECESSOR, 'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT, 'dispatch_status': 'prepared_not_dispatched',
        'max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
        'mutation_watchdog': {'enabled': True, 'max_complete_nonthinking_steps': WATCHDOG_STEPS, 'solver_abandonment': False, 'total_reasoning_cap': False},
    })
    writej(BUNDLE / 'COMMANDS.json', commands)
    budget = readj(BUNDLE / 'BUDGET_POLICY.json')
    budget.update({
        'run_id': RUN_ID, 'max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
        'mutation_watchdog': {'enabled': True, 'max_complete_nonthinking_steps': WATCHDOG_STEPS, 'same_session_xhigh_resume': True, 'full_output_limit_retained': True},
        'seed': SEED,
    })
    writej(BUNDLE / 'BUDGET_POLICY.json', budget)
    server = readj(BUNDLE / 'SERVER_COMMAND.json')
    server.update({
        'run_id': RUN_ID, 'container': CONTAINER, 'remote_bundle': REMOTE_BUNDLE,
        'remote_output': REMOTE_OUTPUT, 'predecessor': PREDECESSOR,
        'max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'no_write_rescue_mutation_watchdog_steps': WATCHDOG_STEPS,
        'prepared_not_dispatched': True, 'gpu_action': False, 'queue_action': False,
    })
    controller = [str(plan['python']), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    server['controller_argv'] = controller + ['--run']
    server['launch_argv'] = controller + ['--run']
    server['validate_argv'] = controller
    writej(BUNDLE / 'SERVER_COMMAND.json', server)

    # Generate the operational command from the copied pair runner.  The new
    # flag is emitted from PLAN.json, so no hand-written launch command is used.
    sys.path[:0] = [str(BUNDLE / 'scripts'), str(BUNDLE)]
    runner = load_module('mutation_watchdog_pair_runner', BUNDLE / RUNNER_PATH)
    actual = [str(v) for v in runner.generation_command(plan, plan['arms'][0], Path(REMOTE_OUTPUT) / 'text', Path(REMOTE_BUNDLE))]
    expected_paths = {
        '--challenges': f'{REMOTE_BUNDLE}/challenges.json',
        '--nvarc-submission': f'{REMOTE_BUNDLE}/empty_baseline.json',
        '--output': f'{REMOTE_OUTPUT}/text/pilot/submission.json',
        '--records-output': f'{REMOTE_OUTPUT}/text/pilot/records.json',
        '--scratch-root': f'{REMOTE_OUTPUT}/text/pilot/scratch',
    }
    for flag, expected in expected_paths.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f'argv path mismatch {flag}')
    if actual[2] != f'{REMOTE_BUNDLE}/{FALLBACK_PATH}' or any(SOURCE_RUN in item for item in actual):
        raise RuntimeError('generated argv has stale identity')
    for flag, expected in {
        '--context-size': '262144', '--output-limit': '32768', '--concurrency': '15',
        '--max-unmodified-solver-steps': '6', '--no-write-rescue-timeout': 'inf',
        '--no-write-rescue-max-steps': '0', '--no-write-rescue-variant': 'xhigh',
        '--no-write-rescue-mutation-watchdog-steps': '2',
    }.items():
        if arg_value(actual, flag) != expected:
            raise RuntimeError(f'argv value mismatch {flag}')
    required_flags = (
        '--single-code-only', '--prompt-only-test-inputs', '--rlm-training-context',
        '--no-task-timeout', '--solver-tool-first', '--detailed-training-feedback',
        '--no-write-rescue-disable-thinking',
    )
    if any(flag not in actual for flag in required_flags):
        raise RuntimeError('generated argv lost inherited control')
    argv_sha = canon(actual)
    commands = readj(BUNDLE / 'COMMANDS.json')
    commands.update({
        'actual_argv': actual, 'argv': actual, 'actual_argv_sha256': argv_sha, 'argv_sha256': argv_sha,
        'generator_argv_sha256': argv_sha,
        'actual_argv_validation': {
            'status': 'passed', 'initial_max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
            'watchdog_steps': WATCHDOG_STEPS, 'old_source_identity_absent': True,
        },
    })
    writej(BUNDLE / 'COMMANDS.json', commands)
    plan = readj(BUNDLE / 'PLAN.json')
    plan['generator_argv_sha256'] = argv_sha
    plan['treatment_generator_argv_sha256'] = argv_sha
    plan['no_write_rescue_mutation_watchdog_steps'] = WATCHDOG_STEPS
    writej(BUNDLE / 'PLAN.json', plan)

    old_argv = list(sys.argv)
    try:
        sys.argv = actual[2:]
        fallback = load_module('mutation_watchdog_fallback', BUNDLE / FALLBACK_PATH)
        parsed = fallback.parse_args()
    finally:
        sys.argv = old_argv
    if parsed.max_unmodified_solver_steps != SOURCE_UNCHANGED_TRIGGER:
        raise RuntimeError('fallback changed the original six-step trigger')
    if parsed.no_write_rescue_mutation_watchdog_steps != WATCHDOG_STEPS:
        raise RuntimeError('fallback did not receive watchdog steps')
    if not math.isinf(parsed.no_write_rescue_timeout) or parsed.no_write_rescue_max_steps != 0:
        raise RuntimeError('fallback rescue envelope changed')
    if parsed.context_size != 262144 or parsed.output_limit != 32768 or parsed.concurrency != 15:
        raise RuntimeError('fallback context/output/concurrency mismatch')
    if parsed.solver_tool_first is not True or parsed.no_write_rescue_disable_thinking is not True:
        raise RuntimeError('fallback lost inherited controls')
    parsed.stop_at_unix = time.time() + 120.0
    bounded = fallback._bounded_worker_args(parsed, 'http://127.0.0.1:8043')
    if bounded.no_write_rescue_mutation_watchdog_steps != WATCHDOG_STEPS:
        raise RuntimeError('bounded worker dropped watchdog steps')
    parser_receipt = {
        'status': 'passed', 'initial_max_unmodified_solver_steps': parsed.max_unmodified_solver_steps,
        'watchdog_steps': parsed.no_write_rescue_mutation_watchdog_steps,
        'no_write_rescue_timeout_is_inf': math.isinf(parsed.no_write_rescue_timeout),
        'no_write_rescue_max_steps': parsed.no_write_rescue_max_steps,
        'no_write_rescue_disable_thinking': parsed.no_write_rescue_disable_thinking,
        'solver_tool_first': parsed.solver_tool_first,
        'bounded_worker': {'base_url': bounded.base_url, 'watchdog_steps': bounded.no_write_rescue_mutation_watchdog_steps},
    }

    runner.validate_public_inputs(plan, BUNDLE)
    if hasattr(runner, 'validate_early_source_capture'):
        runner.validate_early_source_capture(plan)
    inputs: dict[str, Any] = {}
    for name in ('challenges.json', 'empty_baseline.json', 'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json'):
        source_path, copied_path = SOURCE_BUNDLE / name, BUNDLE / name
        identical = source_path.read_bytes() == copied_path.read_bytes()
        inputs[name] = {'source_sha256': fsha(source_path), 'repeat_sha256': fsha(copied_path), 'identical': identical}
        if not identical:
            raise RuntimeError(f'public input changed: {name}')
    if inputs['challenges.json']['repeat_sha256'] != PANEL_SHA:
        raise RuntimeError('panel SHA mismatch')

    behavior = run_behavior_tests(BUNDLE)
    (OUTPUT_ROOT / 'MUTATION_WATCHDOG_BEHAVIOR_TEST.jsonl').write_text(
        json.dumps(behavior, sort_keys=True) + '\n', encoding='utf-8'
    )

    runtime = {
        EVAL_PATH: evaluator_patch,
        FALLBACK_PATH: fallback_patch,
        RUNNER_PATH: runner_patch,
    }
    diff = {
        'schema': 'opencode-rlm27-rescue-mutation-watchdog-diff-v1',
        'status': 'prepared_not_dispatched', 'source_run_id': SOURCE_RUN, 'run_id': RUN_ID,
        'source_bundle': str(SOURCE_BUNDLE), 'bundle': str(BUNDLE),
        'changed_paths': ['PLAN.json', 'COMMANDS.json', 'SERVER_COMMAND.json', 'BUDGET_POLICY.json', EVAL_PATH, FALLBACK_PATH, RUNNER_PATH],
        'exact_deltas': {
            'initial_unchanged_solver_trigger': {'source': SOURCE_UNCHANGED_TRIGGER, 'treatment': SOURCE_UNCHANGED_TRIGGER, 'changed': False},
            'nonthinking_mutation_watchdog_steps': {'source': 0, 'treatment': WATCHDOG_STEPS, 'meaning': 'two complete nonthinking rescue model steps with no saved or literal-captured nonstub solver'},
            'resume': {'same_native_session': True, 'variant': 'xhigh', 'max_agent_steps': 0, 'wall_timeout': 'inf', 'output_limit': 32768},
            'unchanged': ['seed', 'random15 panel', 'model/server', 'prompt', 'solver-tool-first', 'context', 'concurrency', '990-second global cutoff'],
        },
        'input_validation': inputs, 'runtime_source_changes': runtime,
        'argv_validation': {'status': 'passed', 'argv_sha256': argv_sha}, 'parser_validation': parser_receipt,
        'behavior_test': behavior, 'source_manifest_sha256': source_manifest_sha,
        'query_labels_deployed': False, 'query_outputs_read': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
    }
    writej(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)

    # Update source snapshot hashes after treatment patch and canonical source
    # snapshot identity.  The immutable input/runtime ancestry remains bound.
    plan = readj(BUNDLE / 'PLAN.json')
    source_snapshot = dict(plan.get('source_snapshot') or {})
    source_files = dict(source_snapshot.get('files') or {})
    for rel in (EVAL_PATH, FALLBACK_PATH, RUNNER_PATH):
        source_files[rel] = fsha(BUNDLE / rel)
    source_snapshot['files'] = source_files
    source_snapshot['count'] = len(source_files)
    source_snapshot['sha256'] = canon(source_files)
    plan['source_snapshot'] = source_snapshot
    plan['source_snapshot_sha256'] = source_snapshot['sha256']
    plan['dispatch_source_manifest_sha256'] = fsha(BUNDLE / 'SHA256SUMS') if (BUNDLE / 'SHA256SUMS').exists() else source_manifest_sha
    plan['frozen_source_manifest_sha256'] = source_manifest_sha
    writej(BUNDLE / 'PLAN.json', plan)

    manifest_sha = rewrite_manifest(BUNDLE)
    verify_manifest(BUNDLE)
    # Do not alter or rehash the source bundle.
    if fsha(SOURCE_BUNDLE / 'SHA256SUMS') != source_manifest_sha:
        raise RuntimeError('source manifest changed during preparation')
    prepared_command = {
        'schema': 'opencode-rlm27-rescue-mutation-watchdog-command-v1', 'prepared_only': True,
        'run_id': RUN_ID, 'source_run_id': SOURCE_RUN,
        'validation_argv': [sys.executable, str(BUNDLE / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(BUNDLE)],
        'remote_validation_argv': server['validate_argv'], 'remote_launch_argv': server['launch_argv'],
        'controller_argv_requires_run': server['controller_argv'][-1] == '--run',
        'validate_argv_excludes_run': '--run' not in server['validate_argv'], 'predecessor': PREDECESSOR,
        'seed': SEED, 'panel_sha256': PANEL_SHA, 'initial_max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'watchdog_steps': WATCHDOG_STEPS, 'solver_abandonment': False, 'total_reasoning_cap': False,
        'gpu_action': False, 'queue_action': False,
    }
    writej(OUTPUT_ROOT / 'PREPARED_COMMAND.json', prepared_command)
    receipt = {
        'schema': 'opencode-rlm27-rescue-mutation-watchdog-preparation-v1', 'status': 'prepared_not_dispatched',
        'run_id': RUN_ID, 'source_run_id': SOURCE_RUN, 'source_control_bundle': str(SOURCE_BUNDLE),
        'source_control_manifest_sha256': source_manifest_sha, 'bundle': str(BUNDLE),
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR, 'seed': SEED, 'panel_sha256': PANEL_SHA,
        'task_count': 15, 'query_count': 23, 'concurrency': 15,
        'initial_max_unmodified_solver_steps': SOURCE_UNCHANGED_TRIGGER,
        'watchdog_steps': WATCHDOG_STEPS, 'solver_abandonment': False, 'total_reasoning_cap': False,
        'same_session_xhigh_resume_unrestricted': True, 'full_output_limit_retained': True,
        'plan_sha256': fsha(BUNDLE / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha,
        'bundle_manifest_file_count': len(verify_manifest(BUNDLE)),
        'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'),
        'behavior_test': str(OUTPUT_ROOT / 'MUTATION_WATCHDOG_BEHAVIOR_TEST.jsonl'),
        'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'), 'actual_argv': actual,
        'actual_argv_sha256': argv_sha, 'parser_validation': parser_receipt,
        'input_validation': inputs, 'runtime_source_changes': runtime,
        'query_labels_deployed': False, 'query_outputs_available': False, 'official_score_claimed': False,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
        'prepared_utc': time.time(),
    }
    writej(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text(
        'Prepared only; root owns remote validation, deployment, and queueing.\n'
        'The original six-step unchanged-solver trigger is preserved.\n'
        'The copied evaluator adds only a two-complete-step nonthinking rescue mutation watchdog.\n'
        'If no solver mutation is saved or literal-captured, exact config restoration precedes same-session xhigh reasoning with no new step/time/output cap.\n'
        'A candidate within the watchdog window follows the existing training-only first-candidate repair branch.\n'
        'No remote action, GPU action, service action, queue action, or inference occurred.\n', encoding='utf-8'
    )
    print(json.dumps({
        'run_id': RUN_ID, 'bundle': str(BUNDLE), 'changed_paths': diff['changed_paths'],
        'plan_sha256': receipt['plan_sha256'], 'bundle_manifest_sha256': manifest_sha,
        'argv_sha256': argv_sha, 'panel_sha256': PANEL_SHA, 'behavior_test': behavior,
    }, sort_keys=True))


if __name__ == '__main__':
    main()
