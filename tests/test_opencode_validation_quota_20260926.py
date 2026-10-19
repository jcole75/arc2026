"""Exercise the quota decision without starting Kaggle jobs."""
import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import push_readable_opencode_validation_20260923 as launch


@pytest.mark.parametrize('hours,expected', [(168, 10), (10.0001, 10), (10, 0), (0.25, 0), (0, 0), (-0.01, 10)])
def test_reset_window_is_inclusive_wall_clock_hours(hours, expected):
    now = datetime.datetime(2026, 9, 25, 14, tzinfo=datetime.timezone.utc)
    reset = now + datetime.timedelta(hours=hours)
    policy = launch.quota_reserve_policy({'refresh_at': reset.isoformat()}, now=now)
    assert policy['effective_reserve_gpu_hours'] == expected
    assert policy['reserve_waived_near_reset'] == (expected == 0)


@pytest.mark.parametrize('reset', [None, 'invalid', '2026-09-26T00:00:00'])
def test_unverified_reset_keeps_reserve(reset):
    assert launch.quota_reserve_policy({'refresh_at': reset})['effective_reserve_gpu_hours'] == 10


def test_extended_validation_reserves_full_cost():
    assert launch.required_hours(timeout_seconds=4500) == 15.25
    assert launch.required_hours(timeout_seconds=4500, reserve_hours=0) == 5.25


def test_extended_cap_reaches_provider_and_quota_gate(tmp_path, monkeypatch):
    source = tmp_path / 'source.ipynb'
    source.write_text('{}')
    (tmp_path / 'work').mkdir()
    monkeypatch.setattr(launch, 'ROOT', tmp_path)
    monkeypatch.setattr(launch, 'verify', lambda path: {'passed': True})
    monkeypatch.setattr(launch, 'active_validations', lambda: [])
    monkeypatch.setattr(launch, '_fetch_gpu_quota_snapshot', lambda: {
        'refresh_at': None, 'remaining_unreserved_gpu_hours': 20})
    monkeypatch.setattr(sys, 'argv', ['launcher', 'ensemble', '--source', str(source),
                                    '--provider-timeout-seconds', '4500'])
    commands = []
    monkeypatch.setattr(launch.subprocess, 'run', lambda command, **kwargs:
                        commands.append(command))
    launch.main()
    command = commands[0]
    assert command[command.index('--timeout') + 1] == '4500'
    assert command[command.index('--min-remaining-gpu-hours') + 1] == '15.25'
    receipt = json.loads((tmp_path / 'work/opencode-inline-validation-20260923/ensemble_prelaunch.json').read_text())
    assert receipt['maximum_run_gpu_hours'] == 5
    assert receipt['hard_wall_timeout_seconds'] == 4500


@pytest.mark.parametrize('until_reset,remaining,active,allowed,required', [
    (0.25, 6.227405, 0, True, 3.25),  # The expiring quota we unnecessarily left unused.
    (11, 6.227405, 0, False, 13.25),
    (0.25, 3.24, 0, False, 3.25),  # Still need the complete run budget and margin.
    (0.25, 6.24, 1, False, 6.25),  # Account for all four GPUs on the other run, too.
    (0.25, 6.25, 1, True, 6.25),
    (168, 60, 0, True, 13.25),
])
def test_launcher_passes_effective_threshold_to_second_quota_check(
    tmp_path, monkeypatch, until_reset, remaining, active, allowed, required
):
    source = tmp_path / 'source.ipynb'
    source.write_text('{}')
    (tmp_path / 'work').mkdir()
    monkeypatch.setattr(launch, 'ROOT', tmp_path)
    monkeypatch.setattr(launch, 'verify', lambda path: {'passed': True})
    monkeypatch.setattr(launch, 'active_validations', lambda: [{'kind': 'opencode'}] * active)
    reset = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=until_reset)
    monkeypatch.setattr(launch, '_fetch_gpu_quota_snapshot', lambda: {
        'refresh_at': reset.isoformat(), 'remaining_unreserved_gpu_hours': remaining})
    monkeypatch.setattr(sys, 'argv', ['launcher', 'ensemble', '--source', str(source), '--allow-paired-validation'])
    commands = []
    monkeypatch.setattr(launch.subprocess, 'run', lambda command, **kwargs: (
        commands.append(command) or SimpleNamespace(returncode=0)))
    if allowed:
        launch.main()
        assert len(commands) == 1
        command = commands[0]
        assert float(command[command.index('--min-remaining-gpu-hours') + 1]) == required
        assert command[command.index('--timeout') + 1] == '2700'
    else:
        with pytest.raises(SystemExit, match='GPU validation stopped'):
            launch.main()
        assert commands == []
    receipt = json.loads((tmp_path / 'work/opencode-inline-validation-20260923/ensemble_prelaunch.json').read_text())
    assert receipt['required_unreserved_gpu_hours'] == required
    assert receipt['effective_reserve_gpu_hours'] == (0 if until_reset <= 10 else 10)
