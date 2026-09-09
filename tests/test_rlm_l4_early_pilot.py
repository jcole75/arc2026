import hashlib
import json
from pathlib import Path

import pytest
from scripts.run_rlm_l4_early_pilot import commands, observed_server_times, verify_bundle
from scripts import run_rlm_l4_early_pilot as pilot


def test_server_clock_uses_explicit_frozen_launch_field():
    clock = {'launch_requested_unix': 100, 'server_ready_unix': 392}
    runtime = {'server_launch_field': 'launch_requested_unix'}
    assert observed_server_times(clock, runtime, 400) == (100, 392)
    with pytest.raises(ValueError):
        observed_server_times(clock, runtime, 300)
    with pytest.raises(ValueError):
        observed_server_times(clock, {'server_launch_field': 'server_ready_unix'}, 400)
    with pytest.raises(KeyError):
        observed_server_times(clock, {}, 400)


def test_commands_preserve_uncapped_policy_and_host_separation(tmp_path):
    plan = {'run_id': 'pilot', 'runtime': {'python': '/usr/bin/python3',
            'model_port': 8044, 'capture_port': 8045, 'model_id': 'qwen35-9b',
            'opencode': '/workspace/opencode'},
            'fixed_solver_arguments': ['--rlm-training-context', '--landlock-rlm-bridge',
                '--no-task-timeout', '--deadline-seconds', '0', '--sandbox-network-mode', 'landlock']}
    argv = commands(tmp_path / 'bundle', plan, tmp_path / 'output', 123.0)
    generator = argv['generation']
    assert generator[generator.index('--deadline-seconds') + 1] == '0'
    assert '--no-task-timeout' in generator
    assert '--solutions' not in generator
    assert '--worker-sandbox-backend' not in generator
    assert argv['consumer'][argv['consumer'].index('--worker-sandbox-backend') + 1] == 'landlock'
    assert '--watch-timeout-seconds' not in argv['consumer']
    assert Path(generator[generator.index('--early-source-queue') + 1]) == tmp_path / 'output/early_queue'
    assert Path(generator[generator.index('--scratch-root') + 1]) == tmp_path / 'output/pilot/scratch'
    assert argv['consumer'][argv['consumer'].index('--run-started-unix') + 1] == '123.0'


@pytest.mark.parametrize('kind', ['empty', 'missing', 'corrupt', 'escape'])
def test_manifest_rejects_unbound_or_changed_inputs(tmp_path, kind):
    manifest = tmp_path / 'SHA256SUMS'
    data = b'original'
    (tmp_path / 'PLAN.json').write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    manifest.write_text('' if kind == 'empty' else f'{digest}  PLAN.json\n')
    if kind == 'corrupt':
        (tmp_path / 'PLAN.json').write_bytes(b'changed')
    if kind == 'escape':
        manifest.write_text(f'{digest}  ../outside\n')
    with pytest.raises(ValueError):
        verify_bundle(tmp_path)


def launch_plan(tmp_path):
    return {'status': 'frozen_ready_to_dispatch', 'run_id': 'control',
            'seed': 20260909,
            'runtime': {'python': '/usr/bin/python3', 'opencode': '/workspace/opencode',
                        'model_id': 'model', 'model_port': 8041, 'capture_port': 8043,
                        'output_root': str(tmp_path / 'remote-run'),
                        'server_clock_path': '/remote/server-clock.json',
                        'server_clock_sha256': 'a' * 64},
            'fixed_solver_arguments': ['--no-task-timeout', '--deadline-seconds', '0']}


def test_missing_seed_fails_before_network_or_run_markers(tmp_path, monkeypatch):
    plan = launch_plan(tmp_path)
    del plan['seed']
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'PLAN.json').write_text(json.dumps(plan))
    # Isolate launch ordering; manifest correctness has separate real-file tests.
    monkeypatch.setattr(pilot, 'verify_bundle', lambda _: None)
    monkeypatch.setattr('sys.argv', ['pilot', '--bundle', str(bundle)])

    def unexpected(*args, **kwargs):
        pytest.fail('Invalid plan reached runtime access')

    monkeypatch.setattr(pilot.urllib.request, 'urlopen', unexpected)
    monkeypatch.setattr(pilot.subprocess, 'Popen', unexpected)
    with pytest.raises(ValueError, match=r'plan.seed'):
        pilot.main()
    assert not Path(plan['runtime']['output_root']).exists()


def test_validate_only_does_not_require_remote_clock_or_server(tmp_path, monkeypatch, capsys):
    plan = launch_plan(tmp_path)
    original = json.dumps(plan, sort_keys=True)
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'PLAN.json').write_text(json.dumps(plan))
    monkeypatch.setattr(pilot, 'verify_bundle', lambda _: None)
    monkeypatch.setattr('sys.argv', ['pilot', '--bundle', str(bundle), '--validate-only'])

    def unexpected(*args, **kwargs):
        pytest.fail('Validation-only mode accessed the runtime')

    monkeypatch.setattr(pilot.urllib.request, 'urlopen', unexpected)
    monkeypatch.setattr(pilot.subprocess, 'Popen', unexpected)
    pilot.main()
    assert json.loads(capsys.readouterr().out)['status'] == 'validated_not_dispatched'
    assert not Path(plan['runtime']['output_root']).exists()
    assert json.dumps(json.loads((bundle / 'PLAN.json').read_text()), sort_keys=True) == original


@pytest.mark.parametrize('field,value', [
    ('seed', True), ('seed', '20260909'), ('run_id', ''),
    ('fixed_solver_arguments', '--no-task-timeout'),
    ('fixed_solver_arguments', ['--deadline-seconds', 0]),
    ('runtime.server_clock_sha256', '<bind later>'),
    ('runtime.model_port', 8043), ('runtime.capture_port', True),
    ('runtime.output_root', 'relative-run'),
])
def test_plan_rejects_ambiguous_or_unbound_launch_fields(tmp_path, field, value):
    plan = launch_plan(tmp_path)
    target = plan
    if '.' in field:
        parent, field = field.split('.')
        target = plan[parent]
    target[field] = value
    with pytest.raises(ValueError):
        pilot.validate_plan(plan)


def test_precreated_capture_fails_before_server_or_started(tmp_path, monkeypatch):
    plan = launch_plan(tmp_path)
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    (bundle / 'PLAN.json').write_text(json.dumps(plan))
    root = Path(plan['runtime']['output_root'])
    (root / 'http_capture').mkdir(parents=True)
    evidence = root / 'http_capture/existing-receipt.json'
    evidence.write_text('preserve')
    monkeypatch.setattr(pilot, 'verify_bundle', lambda _: None)
    monkeypatch.setattr('sys.argv', ['pilot', '--bundle', str(bundle)])
    monkeypatch.setattr(pilot.urllib.request, 'urlopen',
                        lambda *a, **k: pytest.fail('Reached server'))
    with pytest.raises(ValueError, match='capture directory already exists'):
        pilot.main()
    assert not (root / 'STARTED').exists()
    assert evidence.read_text() == 'preserve'


@pytest.mark.parametrize('style', ['separate', 'equals'])
def test_panel_manifest_checks_actual_dispatch_path_and_binding(tmp_path, style):
    plan = launch_plan(tmp_path)
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    panel = bundle / 'PANEL_MANIFEST.json'
    panel.write_text('{}')
    (bundle / 'SHA256SUMS').write_text(
        hashlib.sha256(panel.read_bytes()).hexdigest() + '  PANEL_MANIFEST.json\n')

    def set_path(path):
        plan['fixed_solver_arguments'] = (
            ['--task-panel-manifest', str(path)] if style == 'separate'
            else ['--task-panel-manifest=' + str(path)])

    set_path(tmp_path / 'retry2_retry1/bundle/PANEL_MANIFEST.json')
    with pytest.raises(ValueError, match='does not exist'):
        pilot.validate_runtime_inputs(bundle, plan, tmp_path / 'output')
    unbound = tmp_path / 'unbound.json'
    unbound.write_text('{}')
    set_path(unbound)
    with pytest.raises(ValueError, match='not bound'):
        pilot.validate_runtime_inputs(bundle, plan, tmp_path / 'output')
    set_path(panel)
    pilot.validate_runtime_inputs(bundle, plan, tmp_path / 'output')
