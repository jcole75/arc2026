"""Exercise the actual frozen notebook commands without a model or GPU."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import repair_arcsmith_execution_20260926 as repair  # noqa: E402


def settings(notebook):
    cell = next(repair.source(c) for c in notebook['cells']
                if 'SETTINGS = ' in repair.source(c)
                and not repair.source(c).startswith('%%writefile '))
    return next(ast.literal_eval(n.value) for n in ast.parse(cell).body
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == 'SETTINGS'
                    for t in n.targets))


def command(notebook, tmp_path, public, budget=2000):
    runtime = next(repair.source(c) for c in notebook['cells']
                   if 'def runner_command(' in repair.source(c)
                   and not repair.source(c).startswith('%%writefile '))
    scope = dict(Path=Path, sys=sys, math=math, json=json, now=lambda: 1000,
                 STATE={'bundle': {'path': '/bundle'}, 'runtime': {'binaries':
                        {name: '/bin/' + name for name in ['opencode', 'bwrap', 'proot']}}},
                 SERVER_PORT=8042, MODEL_ID='test-model', STARTED=1000,
                 SETTINGS=settings(notebook), META=settings(notebook),
                 HIDDEN_RERUN=not public,
                 INLINE_VALIDATION_INFO={'enabled': public})
    nodes = [n for n in ast.parse(runtime).body if (
        isinstance(n, ast.FunctionDef) and n.name in ['runner_command', 'publication_deadline']
    ) or (
        isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ['MAX_SECONDS', 'ARCHIVE_RESERVE']
            for t in n.targets)
    )]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'actual-notebook', 'exec'), scope)
    return scope['runner_command'](Path('/panel'), Path('/baseline'), tmp_path, ['a'], 4, budget)


def test_continuous_public_policy_keeps_one_shared_clock(tmp_path):
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    candidate = repair.build(original)
    cmd = command(candidate, tmp_path, True)
    assert '--no-task-timeout' not in cmd
    assert '--solver-tool-first' not in cmd
    for flag in ['--max-unmodified-solver-steps', '--code-delivery-reserve-seconds',
                 '--no-write-rescue-timeout']:
        assert cmd[cmd.index(flag) + 1] == '0'
    assert cmd[cmd.index('--stage-timeout') + 1] == '4200'
    assert '--stop-on-training-pass' in cmd
    assert '--repeated-observation-guard' in cmd
    assert 1000 < float(cmd[cmd.index('--global-stop-unix') + 1]) <= 5080
    assert command(original, tmp_path, False) == command(candidate, tmp_path, False)


def test_public_clock_changes_without_changing_primary_workload():
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    candidate = repair.build(original)
    cell = next(repair.source(c) for c in candidate['cells']
                if 'def prepare_inline_acceptance(' in repair.source(c))
    assert "'max_seconds': 4200, 'primary_seconds': 1200," in cell
    original_settings = next(repair.source(c) for c in original['cells']
                             if repair.source(c).startswith('%%writefile settings.py\n'))
    candidate_settings = next(repair.source(c) for c in candidate['cells']
                              if repair.source(c).startswith('%%writefile settings.py\n'))
    assert original_settings == candidate_settings
    runtime_settings = settings(candidate)
    assert runtime_settings['visible_max_seconds'] == 4200
    assert runtime_settings['visible_archive_reserve_seconds'] == 120
    assert {k: v for k, v in runtime_settings.items() if k != 'visible_max_seconds'} == {
        k: v for k, v in settings(original).items() if k != 'visible_max_seconds'
    }


def test_public_deadline_uses_settings_and_retains_publication_and_archive_reserves(tmp_path):
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    candidate = repair.build(original)
    cmd = command(candidate, tmp_path, True, budget=10000)
    assert float(cmd[cmd.index('--global-stop-unix') + 1]) == 1000 + 4200 - 120 - 120
    previous = command(original, tmp_path, True, budget=10000)
    assert float(previous[previous.index('--global-stop-unix') + 1]) == 1000 + 2400 - 120 - 120


def test_repaired_public_command_is_clamped_to_remaining_time(tmp_path):
    candidate = repair.build(json.loads(repair.DEFAULT_SOURCE.read_text()))
    cmd = command(candidate, tmp_path, True, budget=10000)
    body = next(repair.source(c).split('\n', 1)[1] for c in candidate['cells']
                if repair.source(c).startswith('%%writefile ')
                and repair.source(c).splitlines()[0].endswith('/scripts/run_nvarc_opencode_fallback.py'))
    node = next(n for n in ast.parse(body).body
                if isinstance(n, ast.FunctionDef) and n.name == '_bounded_worker_args')
    scope = dict(argparse=argparse, copy=copy, math=math,
                 time=SimpleNamespace(time=lambda: 4900.0))
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'embedded-fallback', 'exec'), scope)
    args = argparse.Namespace(
        stage_timeout=float(cmd[cmd.index('--stage-timeout') + 1]),
        no_task_timeout='--no-task-timeout' in cmd,
        no_write_rescue_timeout=float(cmd[cmd.index('--no-write-rescue-timeout') + 1]),
        stop_at_unix=float(cmd[cmd.index('--global-stop-unix') + 1]),
        task_budget_seconds=None,
    )
    bounded = scope['_bounded_worker_args'](args, 'http://localhost')
    assert bounded.stage_timeout == 50
    assert bounded.no_write_rescue_timeout == 0
    assert bounded.scheduler_deadline_clamped


def test_statx_source_is_written_and_hashed_before_runtime():
    candidate = repair.build(json.loads(repair.DEFAULT_SOURCE.read_text()), repair.execution_patches())
    cells = [repair.source(c) for c in candidate['cells']]
    shim_index = next(i for i, s in enumerate(cells) if s.startswith('%%writefile ')
                      and s.splitlines()[0].endswith('/scripts/proot_statx_fallback.c'))
    runtime_index = next(i for i, s in enumerate(cells) if 'def proot_cpu_probe(bundle):' in s
                         and not s.startswith('%%writefile '))
    assert shim_index < runtime_index
    gate = next(s for s in cells if 'INLINE_SOURCE_SHA256 = ' in s)
    manifest = next(ast.literal_eval(n.value) for n in ast.parse(gate).body
                    if isinstance(n, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == 'INLINE_SOURCE_SHA256' for t in n.targets))
    for text in cells:
        if text.startswith('%%writefile ') and '/bundle/' in text.splitlines()[0]:
            header, body = text.split('\n', 1)
            name = header.split('/bundle/', 1)[1]
            assert hashlib.sha256(body.encode()).hexdigest() == manifest[name]
            if name.endswith('.py'):
                compile(body, name, 'exec')
    assert candidate['metadata']['arc2026_readable_source']['inline_source_files'] == manifest
    runtime = cells[runtime_index]
    probe = repair.function(runtime, 'proot_cpu_probe')
    assert probe.index('install_proot_statx_compat(bundle)') < probe.index('_activate_solver_package(bundle)')


def test_notebook_statx_compiler_uses_verified_inline_source(tmp_path, monkeypatch):
    if shutil.which('gcc') is None:
        pytest.skip('local C compiler unavailable')
    bundle = tmp_path / 'bundle'
    source_path = bundle / 'scripts/proot_statx_fallback.c'
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes((ROOT / 'scripts/proot_statx_fallback.c').read_bytes())
    expected = hashlib.sha256(source_path.read_bytes()).hexdigest()
    receipts = {}
    scope = dict(Path=Path, subprocess=subprocess, hashlib=hashlib, os=os,
                 STATE={'runtime': {'binaries': {'proot': str(tmp_path / 'proot')}}},
                 INLINE_SOURCE_SHA256={'scripts/proot_statx_fallback.c': expected},
                 remaining=lambda: 60.0, write_json=lambda name, value: receipts.update({name: value}))
    monkeypatch.setenv('ARC_PROOT_STATX_SHIM', '')
    host_preload = os.environ.get('LD_PRELOAD')
    exec(repair.STATX_SETUP, scope)
    scope['install_proot_statx_compat'](bundle)
    receipt = receipts['PROOT_STATX_COMPAT.json']
    binary = Path(receipt['library_path'])
    assert receipt['source_sha256'] == expected
    assert receipt['library_sha256'] == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert binary.stat().st_mode & 0o222 == 0
    assert os.environ['ARC_PROOT_STATX_SHIM'] == str(binary)
    assert os.environ.get('LD_PRELOAD') == host_preload
    source_path.write_text('tampered source')
    with pytest.raises(RuntimeError, match='source hash mismatch'):
        scope['install_proot_statx_compat'](bundle)


@pytest.mark.parametrize('mode', ['single', 'adaptive_two_pass'])
@pytest.mark.parametrize('failed', [False, True])
@pytest.mark.parametrize('embedded', [False, True])
def test_task_releases_repl_after_all_stages_even_on_error(tmp_path, monkeypatch, mode, failed, embedded):
    if embedded:
        candidate = repair.build(json.loads(repair.DEFAULT_SOURCE.read_text()), repair.execution_patches())
        body = next(repair.source(c).split('\n', 1)[1] for c in candidate['cells']
                    if repair.source(c).startswith('%%writefile ') and repair.source(c).splitlines()[0].endswith(
                        '/scripts/run_nvarc_opencode_fallback.py'))
    else:
        body = (ROOT / 'scripts/run_nvarc_opencode_fallback.py').read_text()
    tree = ast.parse(body)
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == '_evaluate_with_repl_cleanup')
    worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_evaluate_job')
    calls = [n for n in ast.walk(worker) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == '_evaluate_with_repl_cleanup']
    assert len(calls) == 3
    progressive = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                       and n.name == '_evaluate_progressive_view')
    assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == '_evaluate_with_repl_cleanup' for n in ast.walk(progressive)) == 1
    cleaned = []
    monkeypatch.setitem(sys.modules, 'arc_training_repl', SimpleNamespace(cleanup_server=cleaned.append))
    scope = {'Path': Path}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), 'frozen-task-cleanup', 'exec'), scope)

    def evaluate(*_args, **_kwargs):
        assert cleaned == []
        if failed:
            raise ValueError('model failed during delivery')
        return ['finished']

    args = SimpleNamespace(scratch_root=tmp_path, airv_mode=mode)
    if failed:
        with pytest.raises(ValueError, match='model failed'):
            scope['_evaluate_with_repl_cleanup'](evaluate, 'abc', {}, [], args=args)
    else:
        assert scope['_evaluate_with_repl_cleanup'](evaluate, 'abc', {}, [], args=args) == ['finished']
    expected = [tmp_path / 'scratch_abc']
    if mode == 'adaptive_two_pass':
        expected += [tmp_path / 'adaptive_two_pass' / phase / 'scratch_abc' for phase in ('first', 'second')]
    assert cleaned == expected


def test_frozen_runner_statx_patch_is_small_and_guest_only():
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    embedded = next(
        repair.source(c).split("\n", 1)[1]
        for c in original["cells"]
        if repair.source(c).startswith("%%writefile ")
        and "src/modules/opencode_arc_runner.py" in repair.source(c).splitlines()[0]
    )
    patched = repair.patch_proot_statx_shim(embedded)
    ast.parse(patched)
    assert patched.count("PROOT_STATX_SHIM_GUEST =") == 1
    assert patched.count("def _resolve_proot_statx_shim") == 1
    assert "ARC_PROOT_STATX_SHIM" in patched
    assert "LD_PRELOAD" in patched
    assert "proot_statx_shim: str | Path | None = None" in patched
    assert "-b\", f\"{source}:{guest}\"" in patched


def test_task_evaluator_preserved_and_repl_is_the_repaired_source():
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    candidate = repair.build(original, repair.execution_patches())

    def embedded(notebook, name):
        return next(repair.source(c).split('\n', 1)[1] for c in notebook['cells']
                    if repair.source(c).startswith('%%writefile ')
                    and repair.source(c).splitlines()[0].endswith('/' + name))

    name = 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    assert repair.function(embedded(original, name), 'evaluate_code_only_task') == (
        repair.function(embedded(candidate, name), 'evaluate_code_only_task'))
    assert embedded(candidate, 'scripts/arc_training_repl.py') == (
        ROOT / 'scripts/arc_training_repl.py').read_text()


def _write_notebook_files(notebook, root, *, path_replacements):
    """Materialize the candidate's ordinary %%writefile cells in a temp root."""
    for cell in notebook['cells']:
        text = repair.source(cell)
        if not text.startswith('%%writefile '):
            continue
        header, body = text.split('\n', 1)
        target = header.removeprefix('%%writefile ').strip()
        for old, new in path_replacements.items():
            target = target.replace(old, str(new))
        # The settings/runtime files use relative targets; all other inline
        # sources are only needed by the hash gate and are kept under bundle.
        target_path = Path(target)
        if not target_path.is_absolute():
            target_path = root / target_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep every inline body byte-identical for the source-hash gates.
        # Redirect runtime mounts through the imported CFG object below.
        target_path.write_text(body, encoding='utf-8')


def _execute_clock_gate(candidate, tmp_path, *, public, mutate_total=None):  # noqa: PLR0912
    """Execute the actual first-cell setup and full primary clock/settings gate."""
    mode = 'public' if public else 'hidden'
    case_index = 0
    while (tmp_path / f'{mode}-{case_index}').exists():
        case_index += 1
    case_root = tmp_path / f'{mode}-{case_index}'
    work = case_root / 'working'
    input_root = case_root / 'input'
    work.mkdir(parents=True)
    competition = input_root / 'competitions/arc-prize-2026-arc-agi-2'
    competition.mkdir(parents=True)
    model = input_root / 'models/jcole75/nvarc-qwen3-4b-step93000/transformers/bfloat16/1'
    model.mkdir(parents=True)
    tasks = {
        key: {'train': [], 'test': [{'input': [[0]]}]}
        for key in ('0934a4d8', '36a08778', '981571dc', 'aa4ec2a5')
    }
    (competition / 'arc-agi_evaluation_challenges.json').write_text(
        json.dumps(tasks), encoding='utf-8')
    (competition / 'arc-agi_test_challenges.json').write_text(
        json.dumps(tasks), encoding='utf-8')
    (competition / 'arc-agi_evaluation_solutions.json').write_text(
        json.dumps({key: [[[0]]] for key in tasks}), encoding='utf-8')

    # Reproduce Kaggle's environment split without touching the host's real
    # /kaggle tree.  The clock condition itself remains the notebook code.
    saved_env = {
        key: os.environ.get(key)
        for key in ('KAGGLE_IS_COMPETITION_RERUN', 'ARC_INLINE_PUBLIC_VALIDATION',
                    'ARC_INLINE_PRIMARY_TASK_IDS', 'ARC_INLINE_PRIMARY_STOP',
                    'ARC_INLINE_CHALLENGES')
    }
    for key in saved_env:
        os.environ.pop(key, None)
    if not public:
        os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    old_modules = {name: sys.modules.get(name) for name in ('settings', 'runtime_compat')}
    try:
        for name in old_modules:
            sys.modules.pop(name, None)
        os.chdir(work)
        sys.path.insert(0, str(work))
        working_text = str(work)
        input_text = str(input_root)

        def source_matching(predicate):
            return next(repair.source(c) for c in candidate['cells'] if predicate(repair.source(c)))

        first = source_matching(lambda text: 'def prepare_inline_acceptance(' in text)
        first = first.replace('/kaggle/working', working_text).replace('/kaggle/input', input_text)
        scope = {}
        exec(compile(first, 'candidate-first-cell', 'exec'), scope)

        _write_notebook_files(
            candidate,
            work,
            path_replacements={'/kaggle/working': work, '/kaggle/input': input_root},
        )
        manifest_cell = source_matching(
            lambda text: text.startswith('# Exact checksums of the readable source cells.'))
        exec(compile(manifest_cell, 'candidate-inline-manifest-cell', 'exec'), scope)
        bundle_cell = source_matching(lambda text: text.startswith('from pathlib import Path\nINLINE_ROOT ='))
        bundle_cell = bundle_cell.replace('/kaggle/working', working_text)
        exec(compile(bundle_cell, 'candidate-inline-bundle-cell', 'exec'), scope)
        # The writefile helper above also wrote the C/runtime bundle.  Execute
        # the hidden-only clock initializer exactly as the notebook does.
        # Model-library imports are outside this clock test; keep all actual
        # settings and clock statements while preventing their import effects.
        sys.modules['runtime_compat'] = ModuleType('runtime_compat')
        early = source_matching(lambda text: '_EARLY_CLOCK_PATH' in text and 'hidden_rerun()' in text)
        early = early.replace('/kaggle/working', working_text).replace('/kaggle/input', input_text)
        exec(compile(early, 'candidate-early-clock-cell', 'exec'), scope)

        # Keep the canonical runtime files byte-identical while pointing the
        # full gate at this test's synthetic competition/model mounts.
        cfg = __import__('settings')
        cfg.MODEL_PATH = str(model)
        cfg.TEST_CHALLENGES_PATH = str(competition / 'arc-agi_test_challenges.json')
        cfg.EVALUATION_CHALLENGES_PATH = str(
            competition / 'arc-agi_evaluation_challenges.json')

        gate = source_matching(
            lambda text: 'shared deadline receipt was not started by the first execution cell' in text)
        gate = gate.replace('/kaggle/working', working_text).replace('/kaggle/input', input_text)
        if mutate_total is not None:
            clock_path = work / 'nvarc_opencode_clock.json'
            clock = json.loads(clock_path.read_text())
            clock['total_seconds'] = mutate_total
            clock_path.write_text(json.dumps(clock) + '\n')
        try:
            exec(compile(gate, 'candidate-primary-settings-gate', 'exec'), scope)
        except RuntimeError as exc:
            if mutate_total is None:
                raise
            assert str(exc) == 'shared deadline receipt was not started by the first execution cell'
            return {'rejected': True, 'scope': scope, 'work': work}
        if mutate_total is not None:
            raise AssertionError('malformed clock unexpectedly passed the primary gate')
        clock = json.loads((work / 'nvarc_opencode_clock.json').read_text())
        assert clock['total_seconds'] == (4200 if public else 12 * 3600)
        assert clock['deadline_started_in_first_execution_cell'] is True
        assert clock['fallback_source_sha256'] == scope['INLINE_SOURCE_SHA256']
        return {'rejected': False, 'scope': scope, 'work': work}
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        for name, module in old_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_full_primary_settings_clock_gate_matches_first_cell_and_manifest(tmp_path):
    original = json.loads(repair.DEFAULT_SOURCE.read_text())
    original_gate = next(repair.source(c) for c in original['cells']
                         if 'shared deadline receipt was not started by the first execution cell' in repair.source(c))
    assert '(2400 if CFG.PUBLIC_VALIDATION else 12 * 3600)' in original_gate
    candidate = repair.build(original, repair.execution_patches())

    public = _execute_clock_gate(candidate, tmp_path, public=True)
    assert public['rejected'] is False
    _execute_clock_gate(candidate, tmp_path, public=True, mutate_total=4199)

    hidden = _execute_clock_gate(candidate, tmp_path, public=False)
    assert hidden['rejected'] is False
    _execute_clock_gate(candidate, tmp_path, public=False, mutate_total=43199)
