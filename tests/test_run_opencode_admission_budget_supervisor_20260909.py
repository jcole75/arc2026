from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_opencode_admission_budget_supervisor_20260909 as supervisor


PAIR = textwrap.dedent(
    """
    import json
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    bundle = Path(sys.argv[sys.argv.index('--bundle') + 1])
    plan = json.loads((bundle / 'PLAN.json').read_text())
    root = Path(plan['remote_output'])
    arm = root / plan['arms'][0]['name']
    pilot = arm / 'pilot'
    marker_dir = pilot / 'host_admissions'
    marker_dir.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'QUEUED').write_text(str(time.time()))
    (root / 'STARTED').write_text(str(time.time()))
    fallback = bundle / 'scripts' / 'run_nvarc_opencode_fallback.py'
    child = subprocess.Popen([
        sys.executable, '-u', str(fallback), '--single-code-only',
        '--airv-mode', 'single', '--output', str(pilot / 'submission.json'),
        '--records-output', str(pilot / 'records.json'), '--scratch-root',
        str(pilot / 'scratch'), '--duration', str(plan['child_duration']),
    ])
    for task_id in plan['task_ids']:
        (marker_dir / (str(task_id) + '.json')).write_text(json.dumps({
            'schema': 'opencode-task-triage-admission-adapter-v1',
            'task_id': str(task_id), 'admitted_unix': time.time(),
            'seed': str(plan['seed']), 'endpoint': 'http://synthetic',
            'pid': child.pid,
        }))
    code = child.wait()
    (root / 'TERMINAL').write_text(str(time.time()))
    if code == 0:
        (root / 'COMPLETED').write_text(str(time.time()))
    raise SystemExit(code)
    """
)


FALLBACK = textwrap.dedent(
    """
    import signal
    import sys
    import time
    from pathlib import Path

    duration = float(sys.argv[sys.argv.index('--duration') + 1])
    stopped = Path(sys.argv[sys.argv.index('--scratch-root') + 1]).parent / 'stopped'
    def stop(_signum, _frame):
        stopped.parent.mkdir(parents=True, exist_ok=True)
        stopped.write_text('stopped')
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, stop)
    time.sleep(duration)
    raise SystemExit(0)
    """
)


def _bundle(tmp_path: Path, *, duration: float, solver_budget: float = 0.10, predecessor_required: bool = False) -> tuple[Path, Path, list[str]]:
    bundle = tmp_path / 'bundle'
    scripts = bundle / 'scripts'
    scripts.mkdir(parents=True)
    (scripts / 'run_rlm_vision_pair.py').write_text(PAIR)
    (scripts / 'run_nvarc_opencode_fallback.py').write_text(FALLBACK)
    task_ids = [f'task-{i:02d}' for i in range(15)]
    root = tmp_path / 'run'
    plan = {
        'schema': 'synthetic', 'run_id': 'synthetic-budget',
        'remote_output': str(root), 'python': sys.executable,
        'arms': [{'name': 'text'}], 'task_ids': task_ids, 'task_count': 15,
        'seed': '20260909', 'panel': 'development15', 'model_id': 'synthetic',
        'solver_budget_seconds': solver_budget, 'child_duration': duration,
        'task_clock_adapter': {'schema': supervisor.TASK_CLOCK_ADAPTER_SCHEMA},
        'query_outputs_on_remote': False, 'query_solution_file_read': False,
        'query_answers_used_for_selection': False, 'public_eval_comparison': False,
    }
    if predecessor_required:
        plan['budget_supervisor_predecessor_result_required'] = True
        plan['predecessor'] = str(tmp_path / 'predecessor')
    (bundle / 'PLAN.json').write_text(json.dumps(plan, sort_keys=True))
    (bundle / 'SHA256SUMS').write_text('synthetic\n')
    return bundle, root, task_ids


def test_validate_only_is_default_and_requires_explicit_run(tmp_path):
    bundle, root, _ = _bundle(tmp_path, duration=0.01)
    completed = subprocess.run(
        [sys.executable, str(Path(supervisor.__file__)), '--bundle', str(bundle), '--budget-seconds', '0.10', '--drain-seconds', '0.05', '--global-budget-seconds', '2'],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report['status'] == 'ready_or_pending'
    assert report['admissions_seen'] == 0
    assert not (root / 'STARTED').exists()


def test_budget_cutoff_uses_pidfd_and_preserves_terminal_without_completed(tmp_path):
    bundle, root, _ = _bundle(tmp_path, duration=10.0)
    result = supervisor.run_supervised(bundle, budget_seconds=0.10, drain_seconds=0.05, global_budget_seconds=2, poll_seconds=0.01)
    assert result['status'] == 'budget_censored'
    assert (root / 'TERMINAL').exists()
    assert not (root / 'COMPLETED').exists()
    assert (root / 'BUDGET_SIGNAL_INTENT.json').exists()
    assert (root / 'BUDGET_CENSORED.json').exists()
    assert json.loads((root / 'BUDGET_CENSORED.json').read_text())['status'] == 'budget_censored'
    assert (root / 'text' / 'pilot' / 'stopped').read_text() == 'stopped'


def test_natural_completion_is_distinct_from_budget_censoring(tmp_path):
    bundle, root, _ = _bundle(tmp_path, duration=0.01, solver_budget=0.50)
    result = supervisor.run_supervised(bundle, budget_seconds=0.50, drain_seconds=0.01, global_budget_seconds=2, poll_seconds=0.01)
    assert result['status'] == 'natural_complete'
    assert (root / 'TERMINAL').exists()
    assert (root / 'COMPLETED').exists()
    assert not (root / 'BUDGET_CENSORED.json').exists()
    assert not (root / 'BUDGET_SIGNAL_INTENT.json').exists()


def test_global_guard_stops_owned_child_when_an_admission_is_missing(tmp_path):
    bundle, root, _ = _bundle(tmp_path, duration=10.0)
    pair = bundle / 'scripts' / 'run_rlm_vision_pair.py'
    pair.write_text(PAIR.replace("for task_id in plan['task_ids']:", "for task_id in plan['task_ids'][:-1]:"))
    result = supervisor.run_supervised(bundle, budget_seconds=0.10, drain_seconds=0.05, global_budget_seconds=0.35, poll_seconds=0.01)
    assert result['status'] == 'infrastructure_failure'
    assert result['reason'] == 'global_guard_before_all_admissions'
    assert (root / 'TERMINAL').exists()
    assert not (root / 'COMPLETED').exists()
    assert (root / 'text' / 'pilot' / 'stopped').read_text() == 'stopped'
    intent = json.loads((root / 'BUDGET_SIGNAL_INTENT.json').read_text())
    assert not Path('/proc', str(intent['generation_pid'])).exists()


def test_invalid_seed_marker_is_not_admission_evidence(tmp_path):
    bundle, root, task_ids = _bundle(tmp_path, duration=0.01)
    marker_dir = root / 'text' / 'pilot' / 'host_admissions'
    marker_dir.mkdir(parents=True)
    for task_id in task_ids:
        (marker_dir / f'{task_id}.json').write_text(json.dumps({
            'schema': supervisor.ADMISSION_SCHEMA, 'task_id': task_id,
            'admitted_unix': 10.0, 'seed': 'wrong', 'endpoint': 'http://x', 'pid': 1,
        }))
    plan, _ = supervisor._read_plan(bundle)
    info = supervisor._validate_plan(bundle, plan, budget_seconds=0.10, drain_seconds=0.05, global_budget_seconds=2)
    found, problems = supervisor._scan_admissions(marker_dir, info['task_ids'], info['seed'])
    assert not found
    assert all(problem.startswith('invalid:') for problem in problems)


def test_successor_gate_rejects_terminal_infrastructure_predecessor(tmp_path):
    bundle, _root, _ = _bundle(tmp_path, duration=0.01, predecessor_required=True)
    predecessor = tmp_path / 'predecessor'
    predecessor.mkdir()
    (predecessor / 'TERMINAL').write_text('1')
    (predecessor / 'BUDGET_RESULT.json').write_text(json.dumps({'status': 'infrastructure_failure'}))
    plan, _ = supervisor._read_plan(bundle)
    info = supervisor._validate_plan(bundle, plan, budget_seconds=0.10, drain_seconds=0.05, global_budget_seconds=2)
    with pytest.raises(supervisor.GateFailed):
        supervisor._predecessor_gate(info)
