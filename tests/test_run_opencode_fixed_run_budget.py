from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import textwrap

import pytest


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "fixed_run_budget", ROOT / "scripts/run_opencode_fixed_run_budget.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


PAIR = textwrap.dedent(
    """
    import json
    import subprocess
    import sys
    import time
    from pathlib import Path

    bundle = Path(sys.argv[sys.argv.index('--bundle') + 1]).resolve()
    plan = json.loads((bundle / 'PLAN.json').read_text())
    root = Path(plan['remote_output'])
    arm = root / plan['arms'][0]['name']
    pilot = arm / 'pilot'
    pilot.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'QUEUED').write_text(str(time.time()))
    time.sleep(float(plan.get('queue_delay', 0)))
    (root / 'STARTED').write_text(str(time.time()))
    (pilot / 'submission.json').write_text('{"original": []}')
    (pilot / 'records.json').write_text('{"records": []}')
    if plan.get('no_child'):
        time.sleep(float(plan.get('terminal_delay', 0.1)))
        (root / 'TERMINAL').write_text(str(time.time()))
        raise SystemExit(0)
    fallback = bundle / 'scripts' / 'run_nvarc_opencode_fallback.py'
    command = [sys.executable, '-u', str(fallback), '--single-code-only',
               '--airv-mode', 'single', '--output', str(pilot / 'submission.json'),
               '--records-output', str(pilot / 'records.json'), '--scratch-root',
               str(pilot / 'scratch'), '--duration', str(plan.get('child_duration', 0.01))]
    (arm / 'command.json').write_text(json.dumps(command))
    child = subprocess.Popen(command)
    code = child.wait()
    (root / 'TERMINAL').write_text(str(time.time()))
    if code == 0:
        (root / 'COMPLETED').write_text(str(time.time()))
    raise SystemExit(code)
    """
)


FALLBACK = textwrap.dedent(
    """
    import argparse
    import signal
    import sys
    import time
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch-root', required=True)
    parser.add_argument('--duration', type=float, required=True)
    args, _ = parser.parse_known_args()
    stopped = Path(args.scratch_root).parent / 'stopped'
    def stop(_signum, _frame):
        stopped.write_text('SIGTERM')
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, stop)
    time.sleep(args.duration)
    """
)


STUBBORN_FALLBACK = textwrap.dedent(
    """
    import argparse
    import signal
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument('--duration', type=float, required=True)
    args, _ = parser.parse_known_args()
    signal.signal(signal.SIGTERM, lambda _signum, _frame: None)
    time.sleep(args.duration)
    """
)


def _bundle(
    tmp_path: Path,
    *,
    budget: float = 0.5,
    child_duration: float = 0.01,
    queue_delay: float = 0.0,
    no_child: bool = False,
) -> tuple[Path, Path]:
    bundle = tmp_path / 'bundle'
    scripts = bundle / 'scripts'
    scripts.mkdir(parents=True)
    (scripts / 'run_rlm_vision_pair.py').write_text(PAIR)
    (scripts / 'run_nvarc_opencode_fallback.py').write_text(FALLBACK)
    run_root = tmp_path / 'run'
    plan = {
        'run_id': 'fixed-budget-test',
        'remote_output': str(run_root),
        'python': sys.executable,
        'external_budget_seconds': budget,
        'arms': [{'name': 'original', 'policy': 'original', 'vision': False}],
        'task_ids': [f'task-{i:02d}' for i in range(15)],
        'task_count': 15,
        'queue_delay': queue_delay,
        'child_duration': child_duration,
        'no_child': no_child,
    }
    (bundle / 'PLAN.json').write_text(json.dumps(plan, sort_keys=True) + '\n')
    manifest = []
    for path in (bundle / 'PLAN.json', scripts / 'run_rlm_vision_pair.py', scripts / 'run_nvarc_opencode_fallback.py'):
        manifest.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle)}')
    (bundle / 'SHA256SUMS').write_text('\n'.join(manifest) + '\n')
    return bundle, run_root


def test_validation_requires_frozen_manifest_and_plan_budget(tmp_path: Path) -> None:
    bundle, _ = _bundle(tmp_path)
    report = MODULE.validation_report(bundle)
    assert report['status'] == 'ready'
    assert report['budget_seconds'] == 0.5
    (bundle / 'PLAN.json').write_text((bundle / 'PLAN.json').read_text().replace('0.5', '0.6'))
    with pytest.raises(MODULE.BudgetError, match='SHA256SUMS'):
        MODULE.validate_bundle(bundle)


def test_budgeted_public_rlm30_uses_same_owned_child_guard(tmp_path: Path) -> None:
    bundle, run_root = _bundle(tmp_path, budget=0.12, child_duration=10.0)
    plan_path = bundle / 'PLAN.json'
    plan = json.loads(plan_path.read_text())
    plan.update(budgeted_rlm30=True, public_eval_single_arm=True,
                single_arm_command_reference='matched_public_rlm_plus_compaction',
                task_count=30, task_ids=[f'task-{i:02d}' for i in range(30)],
                arms=[{'name': 'text', 'policy': 'rlm', 'vision': False}])
    plan_path.write_text(json.dumps(plan, sort_keys=True) + '\n')
    manifest = []
    for path in (plan_path, bundle / 'scripts/run_rlm_vision_pair.py',
                 bundle / 'scripts/run_nvarc_opencode_fallback.py'):
        manifest.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle)}')
    (bundle / 'SHA256SUMS').write_text('\n'.join(manifest) + '\n')
    result = MODULE.run_supervised(bundle, poll_seconds=0.01)
    assert result['status'] == 'budget_censored'
    assert result['arm_name'] == 'text'
    assert (run_root / 'text/pilot/stopped').read_text() == 'SIGTERM'
    assert (run_root / 'external_budget_snapshots/after_stop/submission.json').is_file()


def test_budget_starts_after_started_and_signals_only_owned_child(tmp_path: Path) -> None:
    bundle, run_root = _bundle(
        tmp_path, budget=0.12, child_duration=10.0, queue_delay=0.15
    )
    result = MODULE.run_supervised(bundle, poll_seconds=0.01)

    assert result['status'] == 'budget_censored'
    assert result['queue_time_not_charged'] is True
    assert result['cutoff_unix'] - result['started_unix'] == pytest.approx(0.12)
    assert (run_root / 'TERMINAL').is_file()
    assert not (run_root / 'COMPLETED').is_file()
    assert (run_root / 'external_budget_snapshots/before_stop/submission.json').read_text() == '{"original": []}'
    assert (run_root / 'external_budget_snapshots/after_stop/records.json').is_file()
    intent = json.loads((run_root / 'EXTERNAL_BUDGET_SIGNAL_INTENT.json').read_text())
    assert intent['signal'] == 'SIGTERM'
    assert intent['generation_argv_sha256']
    assert (run_root / 'original/pilot/stopped').read_text() == 'SIGTERM'
    assert result['actual_elapsed_seconds'] >= 0.12


@pytest.mark.skipif(
    not hasattr(os, 'pidfd_open') or not hasattr(MODULE.signal, 'pidfd_send_signal'),
    reason='pidfd signaling is unavailable',
)
def test_budget_escalates_only_identity_bound_stubborn_child(tmp_path: Path) -> None:
    bundle, run_root = _bundle(tmp_path, budget=0.08, child_duration=10.0)
    fallback = bundle / 'scripts/run_nvarc_opencode_fallback.py'
    fallback.write_text(STUBBORN_FALLBACK)
    manifest = []
    for path in (bundle / 'PLAN.json', bundle / 'scripts/run_rlm_vision_pair.py', fallback):
        manifest.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle)}')
    (bundle / 'SHA256SUMS').write_text('\n'.join(manifest) + '\n')

    result = MODULE.run_supervised(
        bundle,
        poll_seconds=0.01,
        termination_grace_seconds=0.05,
    )

    assert result['status'] == 'budget_censored'
    assert result['kill_details']['signal'] == 'SIGKILL'
    assert result['kill_details']['grace_seconds'] == pytest.approx(0.05)
    assert result['actual_elapsed_seconds'] < 2.0
    assert (run_root / 'TERMINAL').is_file()


def test_missing_child_at_cutoff_records_attention_and_does_not_kill_controller(tmp_path: Path) -> None:
    bundle, run_root = _bundle(
        tmp_path, budget=0.03, no_child=True, queue_delay=0.08, child_duration=0.01
    )
    result = MODULE.run_supervised(bundle, poll_seconds=0.01)

    assert result['status'] == 'attention_owned_generation_missing_at_cutoff'
    assert (run_root / 'EXTERNAL_BUDGET_ATTENTION.json').is_file()
    assert (run_root / 'TERMINAL').is_file()
    assert not (run_root / 'EXTERNAL_BUDGET_SIGNAL_INTENT.json').exists()


@pytest.mark.skipif(
    not hasattr(os, 'pidfd_open') or not hasattr(MODULE.signal, 'pidfd_send_signal'),
    reason='pidfd signaling is unavailable',
)
def test_failed_pidfd_signal_is_recorded_once_and_observation_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Leave enough startup margin for the short-lived Python controller and
    # fallback to publish command.json before the cutoff.
    bundle, run_root = _bundle(tmp_path, budget=0.5, child_duration=0.8)

    def fail_pidfd_signal(*_args: object, **_kwargs: object) -> None:
        raise OSError('synthetic pidfd failure')

    monkeypatch.setattr(MODULE.signal, 'pidfd_send_signal', fail_pidfd_signal)
    result = MODULE.run_supervised(bundle, poll_seconds=0.01)

    assert result['status'] == 'attention_owned_generation_missing_at_cutoff'
    assert (run_root / 'EXTERNAL_BUDGET_SIGNAL_INTENT.json').is_file()
    assert (run_root / 'external_budget_snapshots/before_stop/SNAPSHOT.json').is_file()
    assert (run_root / 'TERMINAL').is_file()
    assert (run_root / 'COMPLETED').is_file()
    assert not (run_root / 'original/pilot/stopped').exists()
    status = json.loads((run_root / 'EXTERNAL_BUDGET_STATUS.json').read_text())
    assert status['status'] == result['status']
    assert result['natural_completion'] is False
