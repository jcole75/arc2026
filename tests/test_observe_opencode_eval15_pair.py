import json
import os
import shlex
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scripts.observe_opencode_eval15_pair import task_points


class TaskMacroScoreTests(unittest.TestCase):
    def test_second_answer_and_partial_multi_query_task(self):
        guesses = [{'attempt_1': [[0]], 'attempt_2': [[7]]},
                   {'attempt_1': [[8]], 'attempt_2': [[8]]}]
        self.assertEqual(task_points(guesses, [[[7]], [[8]]], 1), 0.5)
        self.assertEqual(task_points(guesses, [[[7]], [[8]]], 2), 1.0)

    def test_missing_queries_remain_in_denominator(self):
        self.assertEqual(task_points([{'attempt_1': [[7]]}], [[[7]], [[8]]], 2), 0.5)

    def test_duplicate_correct_answers_count_once(self):
        self.assertEqual(task_points([{'attempt_1': [[7]], 'attempt_2': [[7]]}], [[[7]]], 2), 1.0)


def test_matched_public_observer_scores_consistent_immutable_frontier(tmp_path):
    import json, hashlib
    from scripts.observe_opencode_eval15_pair import score
    control, archive = tmp_path/'control', tmp_path/'archive'
    control.mkdir(); archive.mkdir()
    task = {'t': {'train': [], 'test': [{'input': [[0]]}, {'input': [[0]]}]}}
    raw = json.dumps(task)
    (control/'challenges.json').write_text(raw)
    (control/'PLAN.json').write_text(json.dumps({'public_eval_comparison': True,
        'challenge_sha256': hashlib.sha256(raw.encode()).hexdigest(),
        'arms': [{'name': 'rlm'}, {'name': 'original'}]}))
    labels = tmp_path/'host_only.json'; labels.write_text(json.dumps({'t': [[[7]], [[8]]]}))
    for arm in ('rlm', 'original'):
        root=archive/arm; (root/'pilot').mkdir(parents=True)
        (root/'GLOBAL_STARTED_UNIX').write_text('100')
        (root/'GENERATION_FROZEN').write_text('130')
        sub={'t': [{'attempt_1': [[0]], 'attempt_2': [[7]]}]}
        digest=hashlib.sha256(json.dumps(sub,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        (root/'pilot/submission.json').write_text(json.dumps(sub))
        (root/'pilot/records.json').write_text(json.dumps({'records':[{'task_id':'t'}],
           'metadata':{'checkpoint_sequence':1,'last_checkpoint_unix':120,
                       'last_checkpoint_submission_sha256':digest}}))
    result=score(control,archive,'remote',solutions_path=labels)
    assert result['all_arms_frozen']
    assert result['arms']['rlm']['official_top2_points']==0.5
    assert result['arms']['rlm']['official_top1_points']==0
    assert result['arms']['rlm']['checkpoint_startup_inclusive_seconds']==20
    saved=list((control/'live_score/checkpoints/rlm').glob('*.json'))
    before=saved[0].read_bytes()
    score(control,archive,'remote',solutions_path=labels)
    assert saved[0].read_bytes()==before
    # Simulate rsync observing a new submission before its matching records.
    (archive/'rlm/pilot/submission.json').write_text(json.dumps({'t': []}))
    result=score(control,archive,'remote',solutions_path=labels)
    assert not result['all_arms_frozen']
    assert result['arms']['rlm']['status']=='awaiting_consistent_checkpoint'
    assert len(list((control/'live_score/checkpoints/rlm').glob('*.json')))==1
    # A failed root may leave the second arm unstarted; the observer must
    # expose terminal incompleteness instead of waiting forever for both arms.
    (archive/'TERMINAL').write_text('140')
    result=score(control,archive,'remote',solutions_path=labels)
    assert result['run_terminal'] is True
    assert result['status']=='terminal_incomplete'


def test_reported_tokens_deduplicate_query_rows_and_remain_lower_bound():
    from scripts.observe_opencode_eval15_pair import reported_task_tokens
    row={'task_id':'t','stages':[{'model_result':{'usage':{'prompt_tokens':40,'completion_tokens':10,'total_tokens':50}}}]}
    result=reported_task_tokens([row,dict(row)])
    assert result['total']==50
    assert result['measured_completed_tasks']==1
    assert result['incomplete'] and not result['exact']
    assert not reported_task_tokens([{'task_id':'missing'}])['available']


def test_public_single_arm_mode_accepts_exact_text_arm_only():
    from scripts.observe_opencode_eval15_pair import arm_names

    assert arm_names({'public_eval_single_arm': True,
                      'arms': [{'name': 'text', 'vision': False}]}) == ('text',)


def test_independent_original_baseline_has_one_scored_arm():
    from scripts.observe_opencode_eval15_pair import arm_names

    plan = {'public_eval_single_arm': True, 'public_eval_comparison': True,
            'arms': [{'name': 'original', 'policy': 'original', 'vision': False}]}
    assert arm_names(plan) == ('original',)
    with pytest.raises(ValueError):
        arm_names({**plan, 'arms': [{'name': 'original', 'policy': 'rlm', 'vision': False}]})


def test_public_single_arm_mode_rejects_matched_or_wrong_arm_shapes():
    from scripts.observe_opencode_eval15_pair import arm_names

    with pytest.raises(ValueError, match='one text arm'):
        arm_names({'public_eval_single_arm': True,
                   'arms': [{'name': 'original'}, {'name': 'rlm'}]})
    with pytest.raises(ValueError, match='one text arm'):
        arm_names({'public_eval_single_arm': True,
                   'arms': [{'name': 'images'}]})
    with pytest.raises(ValueError, match='one text arm'):
        arm_names({'public_eval_single_arm': True,
                   'arms': [{'name': 'text'}, 'extra']})
    with pytest.raises(ValueError, match='matched comparison'):
        arm_names({'public_eval_single_arm': True,
                   'public_eval_comparison': True,
                   'arms': [{'name': 'text'}]})
    with pytest.raises(ValueError, match='literal true'):
        arm_names({'public_eval_single_arm': 'true',
                   'arms': [{'name': 'text'}]})


def _runtime_metrics_fixture(tmp_path, *, arm='rlm', run_id='run', container='container'):
    import json

    archive = tmp_path / 'archive'
    arm_root = archive / arm
    metrics_root = arm_root / 'runtime_metrics_snapshots'
    metrics_root.mkdir(parents=True)
    (arm_root / 'GLOBAL_STARTED_UNIX').write_text('1000\n')
    metrics = '\n'.join([
        'vllm:prompt_tokens_total{engine="0",model_name="model"} 110.0',
        'vllm:generation_tokens_total{engine="0",model_name="model"} 24.0',
        'vllm:num_requests_running{engine="0",model_name="model"} 4.0',
        'vllm:num_requests_waiting{engine="0",model_name="model"} 1.0',
    ])
    raw = {
        'observed_unix': 1001.25,
        'endpoint': 'http://127.0.0.1:8016/metrics',
        'metrics': metrics,
    }
    snapshot = metrics_root / '1001.json'
    snapshot.write_text(json.dumps(raw))
    attribution = {
        'run_id': run_id,
        'arm': arm,
        'container': container,
        'arm_started_unix': 1000,
        'container_state_verified': {
            'status': 'running',
            'started_at': '1970-01-01T00:16:40Z',
        },
    }
    (metrics_root / '1001_attribution.json').write_text(json.dumps(attribution))
    plan = {
        'run_id': run_id,
        'model_port': 8016,
        'container': container,
        'public_eval_comparison': True,
        'arms': [{'name': 'original'}, {'name': arm}],
    }
    return plan, archive, snapshot


def test_vllm_metrics_snapshot_parses_and_publishes_compact_sidecar(tmp_path):
    from scripts.observe_opencode_eval15_pair import capture_vllm_metrics_snapshot

    plan, archive, snapshot = _runtime_metrics_fixture(tmp_path)
    result = capture_vllm_metrics_snapshot(plan, archive, 'rlm')

    assert result['status'] == 'available'
    assert result['prompt_tokens_total'] == 110
    assert result['generation_tokens_total'] == 24
    assert result['running_requests'] == 4
    assert result['waiting_requests'] == 1
    assert result['exact'] is False
    assert result['incomplete'] is True
    compact = snapshot.with_name('1001_compact.json')
    assert compact.is_file()
    assert json.loads(compact.read_text())['counter_scope'].startswith('vLLM')


def test_vllm_metrics_snapshot_prefers_atomic_latest_pointer(tmp_path):
    from scripts.observe_opencode_eval15_pair import capture_vllm_metrics_snapshot

    plan, archive, snapshot = _runtime_metrics_fixture(tmp_path)
    metrics_root = snapshot.parent
    # A newer malformed raw file must not displace the explicitly published
    # pointer to the latest identity-bound valid sample.
    (metrics_root / '9999.json').write_text(json.dumps({
        'observed_unix': 9999, 'metrics': 'not a complete sample',
    }))
    (metrics_root / 'LATEST.json').write_text(json.dumps({
        'schema_version': 'opencode-vllm-metrics-v1',
        'run_id': plan['run_id'], 'arm': 'rlm',
        'snapshot_name': snapshot.name, 'observed_unix': 1001.25,
    }))

    result = capture_vllm_metrics_snapshot(plan, archive, 'rlm')

    assert result['status'] == 'available'
    assert result['observed_unix'] == 1001.25
    assert result['prompt_tokens_total'] == 110


def test_terminal_probe_failure_preserves_last_observed_without_making_it_fresh(tmp_path):
    from scripts.observe_opencode_eval15_pair import attach_vllm_runtime_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    control = tmp_path / 'control'
    result = {
        'status': 'terminal_incomplete',
        'all_arms_frozen': False,
        'arms': {'rlm': {'status': 'terminal_incomplete'}},
    }
    current_failure = {
        'status': 'unavailable', 'available': False, 'exact': False,
        'incomplete': True, 'run_id': plan['run_id'], 'arm': 'rlm',
        'error': 'container stopped after terminal record',
    }

    attach_vllm_runtime_metrics(
        result, plan, archive, control, probe_results={'rlm': current_failure},
    )

    current = result['arms']['rlm']['vllm_runtime_metrics']
    historical = result['arms']['rlm']['vllm_runtime_metrics_last_observed']
    assert current['status'] == 'unavailable'
    assert current['available'] is False
    assert historical['status'] == 'last_observed'
    assert historical['available'] is True
    assert historical['historical'] is True
    assert historical['fresh'] is False
    assert historical['exact'] is False
    assert historical['as_of_observed_unix'] == 1001.25
    saved = json.loads((control / 'live_score/LIVE_SCORE.json').read_text())
    assert saved['vllm_runtime_metrics']['rlm']['status'] == 'unavailable'
    assert saved['vllm_runtime_metrics_last_observed']['rlm']['status'] == 'last_observed'


def test_vllm_metrics_snapshot_rejects_wrong_active_arm_attribution(tmp_path):
    import json
    from scripts.observe_opencode_eval15_pair import capture_vllm_metrics_snapshot

    plan, archive, snapshot = _runtime_metrics_fixture(tmp_path)
    sidecar = snapshot.with_name('1001_attribution.json')
    attribution = json.loads(sidecar.read_text())
    attribution['arm'] = 'original'
    sidecar.write_text(json.dumps(attribution))
    result = capture_vllm_metrics_snapshot(plan, archive, 'rlm')

    assert result['status'] == 'unavailable'
    assert 'arm' in result['error']
    assert not snapshot.with_name('1001_compact.json').exists()


def test_vllm_metrics_snapshot_unavailable_does_not_claim_zero(tmp_path):
    from scripts.observe_opencode_eval15_pair import capture_vllm_metrics_snapshot

    plan = {
        'run_id': 'run', 'model_port': 8016, 'container': 'container',
        'public_eval_comparison': True,
    }
    result = capture_vllm_metrics_snapshot(plan, tmp_path / 'archive', 'rlm')

    assert result['status'] == 'unavailable'
    assert result['available'] is False
    assert result['incomplete'] is True
    assert 'prompt_tokens_total' not in result
    assert result['usage_is_billed_or_per_item'] is False
    assert 'GLOBAL_STARTED_UNIX' in result['error']


def test_attach_vllm_metrics_is_a_sidecar_and_preserves_run_status(tmp_path):
    from scripts.observe_opencode_eval15_pair import attach_vllm_runtime_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    control = tmp_path / 'control'
    result = {'status': 'running', 'arms': {'rlm': {'status': 'running'}}}
    projected = attach_vllm_runtime_metrics(result, plan, archive, control)

    assert projected['status'] == 'running'
    assert projected['arms']['rlm']['status'] == 'running'
    assert projected['arms']['rlm']['vllm_runtime_metrics']['status'] == 'available'
    saved = json.loads((control / 'live_score/LIVE_SCORE.json').read_text())
    assert saved['vllm_runtime_metrics']['rlm']['prompt_tokens_total'] == 110


def _remote_probe_response(plan, *, status='available', arm='rlm', container=None,
                           active_arms=None, error=None):
    if container is None:
        container = plan['container']
    payload = {
        'schema_version': 'opencode-vllm-remote-probe-v1',
        'status': status,
        'run_id': plan['run_id'],
        'container': container,
        'model_port': plan['model_port'],
        'observed_unix': 2001.25,
    }
    if status != 'available':
        payload['error'] = error or 'remote probe unavailable'
        payload['active_arms'] = active_arms or []
        return payload
    payload.update({
        'arm': arm,
        'active_arms': active_arms or [{'arm': arm, 'arm_started_unix': 2000}],
        'arm_started_unix': 2000,
        'endpoint': f"http://127.0.0.1:{plan['model_port']}/metrics",
        'metrics': '\n'.join([
            'vllm:prompt_tokens_total{engine="0",model_name="model"} 210.0',
            'vllm:generation_tokens_total{engine="0",model_name="model"} 31.0',
            'vllm:num_requests_running{engine="0",model_name="model"} 2.0',
            'vllm:num_requests_waiting{engine="0",model_name="model"} 0.0',
        ]),
        'container_state_verified': {
            'status': 'running', 'running': True,
            'started_at': '1970-01-01T00:33:20Z', 'container_id': 'id',
        },
    })
    return payload


def test_remote_probe_archives_only_the_uniquely_active_arm(tmp_path):
    from scripts.observe_opencode_eval15_pair import collect_remote_vllm_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    # Replace the fixture's old sample with the current arm marker used by the
    # remote probe; the local parser then verifies the same start binding.
    (archive / 'rlm' / 'GLOBAL_STARTED_UNIX').write_text('2000\n')
    payload = _remote_probe_response(plan)
    calls = []

    def fake_ssh(argv, timeout):
        calls.append((argv, timeout))
        command = shlex.split(argv[-1])
        assert command[:2] == ['python3', '-c']
        assert command[2]  # the probe source
        assert command[3] == '/tmp/remote-run'
        assert command[4] == plan['run_id']
        assert command[5] == plan['container']
        assert command[6] == str(plan['model_port'])
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr='')

    results = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive,
        ssh_base=['ssh', 'test-host'], ssh_runner=fake_ssh, timeout=14,
    )

    assert calls and calls[0][1] == 14
    assert results['rlm']['status'] == 'available'
    assert results['rlm']['prompt_tokens_total'] == 210
    assert results['rlm']['remote_probe_status'] == 'available'
    assert results['original']['status'] == 'unavailable'
    snapshots = list((archive / 'rlm' / 'runtime_metrics_snapshots').glob('*_attribution.json'))
    assert len(snapshots) == 2  # fixture sample plus the newly archived probe


def test_remote_probe_advances_latest_pointer_across_sequential_samples(tmp_path):
    from scripts.observe_opencode_eval15_pair import (
        _last_observed_vllm_metrics,
        collect_remote_vllm_metrics,
    )

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    (archive / 'rlm' / 'GLOBAL_STARTED_UNIX').write_text('2000\n')
    calls = iter((
        _remote_probe_response(plan),
        {**_remote_probe_response(plan),
         'observed_unix': 2002.25,
         'active_arms': [{'arm': 'rlm', 'arm_started_unix': 2000}],
         'metrics': '\n'.join([
             'vllm:prompt_tokens_total{engine="0",model_name="model"} 220.0',
             'vllm:generation_tokens_total{engine="0",model_name="model"} 42.0',
             'vllm:num_requests_running{engine="0",model_name="model"} 1.0',
             'vllm:num_requests_waiting{engine="0",model_name="model"} 0.0',
         ]),
        },
    ))

    def fake_ssh(argv, timeout):
        return SimpleNamespace(returncode=0, stdout=json.dumps(next(calls)), stderr='')

    first = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive, ssh_runner=fake_ssh,
    )
    second = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive, ssh_runner=fake_ssh,
    )

    assert first['rlm']['status'] == 'available'
    assert first['rlm']['prompt_tokens_total'] == 210
    assert second['rlm']['status'] == 'available'
    assert second['rlm']['prompt_tokens_total'] == 220
    pointer = json.loads((archive / 'rlm' / 'runtime_metrics_snapshots' / 'LATEST.json').read_text())
    assert pointer['snapshot_name'] == '2002250000.json'
    historical = _last_observed_vllm_metrics(plan, archive, 'rlm')
    assert historical['status'] == 'last_observed'
    assert historical['as_of_observed_unix'] == 2002.25
    assert historical['prompt_tokens_total'] == 220


def test_remote_probe_reports_ambiguous_or_unavailable_without_reusing_sample(tmp_path):
    from scripts.observe_opencode_eval15_pair import collect_remote_vllm_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    payload = _remote_probe_response(
        plan, status='unavailable',
        active_arms=[{'arm': 'rlm'}, {'arm': 'original'}],
        error='expected exactly one active arm',
    )

    def fake_ssh(argv, timeout):
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr='')

    results = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive, ssh_runner=fake_ssh,
    )

    assert all(value['status'] == 'unavailable' for value in results.values())
    assert all('exactly one active arm' in value['error'] for value in results.values())
    # The prior local sample remains preserved, but is not promoted by the
    # failed current probe; main() passes these unavailable results to the
    # live-score sidecar.
    assert not list((archive / 'rlm' / 'runtime_metrics_snapshots').glob('*_compact.json'))


def test_remote_probe_rejects_container_attribution_mismatch(tmp_path):
    from scripts.observe_opencode_eval15_pair import collect_remote_vllm_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)
    payload = _remote_probe_response(plan, container='other-container')

    def fake_ssh(argv, timeout):
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr='')

    results = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive, ssh_runner=fake_ssh,
    )

    assert all(value['status'] == 'unavailable' for value in results.values())
    assert all('container' in value['error'] for value in results.values())
    assert not list((archive / 'rlm' / 'runtime_metrics_snapshots').glob('*2001250000*'))


def test_remote_probe_timeout_is_a_separate_unavailable_observation(tmp_path):
    from scripts.observe_opencode_eval15_pair import collect_remote_vllm_metrics

    plan, archive, _ = _runtime_metrics_fixture(tmp_path)

    def fake_ssh(argv, timeout):
        raise subprocess.TimeoutExpired(argv, timeout)

    results = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive, ssh_runner=fake_ssh,
    )

    assert all(value['status'] == 'unavailable' for value in results.values())
    assert all('probe failed' in value['error'] for value in results.values())


def test_remote_probe_program_invocation_binds_first_argument_and_rechecks(tmp_path):
    """Run the actual remote probe source with local fake Docker/HTTP endpoints."""
    from scripts.observe_opencode_eval15_pair import _REMOTE_VLLM_PROBE

    metrics = '\n'.join([
        'vllm:prompt_tokens_total{engine="0",model_name="model"} 1.0',
        'vllm:generation_tokens_total{engine="0",model_name="model"} 2.0',
        'vllm:num_requests_running{engine="0",model_name="model"} 3.0',
        'vllm:num_requests_waiting{engine="0",model_name="model"} 0.0',
    ]).encode()

    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib handler API
            self.send_response(200)
            self.end_headers()
            self.wfile.write(metrics)

        def log_message(self, *_args):
            return

    server = HTTPServer(('127.0.0.1', 0), MetricsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote_root = tmp_path / 'remote'
        arm_root = remote_root / 'rlm'
        arm_root.mkdir(parents=True)
        (arm_root / 'STARTED').write_text('2000')
        (arm_root / 'GLOBAL_STARTED_UNIX').write_text('2000')
        fake_bin = tmp_path / 'bin'
        fake_bin.mkdir()
        fake_sudo = fake_bin / 'sudo'
        fake_sudo.write_text(
            '#!/bin/sh\nprintf \'%s\' \'[{"Id":"id","State":{"Running":true,'
            '"Status":"running","StartedAt":"1970-01-01T00:33:20Z"}}]\'\n'
        )
        fake_sudo.chmod(0o755)
        env = dict(os.environ)
        env['PATH'] = f'{fake_bin}:{env.get("PATH", "")}'
        completed = subprocess.run(
            [sys.executable, '-c', _REMOTE_VLLM_PROBE, str(remote_root), 'run',
             'container', str(server.server_port), 'original', 'rlm'],
            capture_output=True, text=True, env=env, timeout=10,
        )
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload['status'] == 'available'
    assert payload['arm'] == 'rlm'
    assert payload['active_arms'][0]['arm'] == 'rlm'
    assert payload['container_state_verified']['running'] is True
    assert payload['container_state_verified']['status'] == 'running'
    assert payload['container_state_verified']['container_id'] == 'id'


def test_final_archive_command_is_resumable_and_uses_idle_timeout_only():
    from scripts import observe_opencode_eval15_pair as observer

    command = observer._final_archive_command(
        '/remote/run', '/tmp/archive', ssh_command='ssh -o BatchMode=yes',
    )
    assert '--partial' in command
    assert '--partial-dir=.rsync-partial' in command
    assert '--timeout=120' in command
    assert command[-2:] == ['ubuntu@192.222.56.189:/remote/run/', '/tmp/archive/']


def test_final_archive_retries_idle_error_without_losing_progress(tmp_path):
    from scripts import observe_opencode_eval15_pair as observer

    archive = tmp_path / 'archive'
    plan = {'run_id': 'terminal-run'}
    calls = []
    responses = iter((
        SimpleNamespace(returncode=30, stdout='', stderr='rsync timeout'),
        SimpleNamespace(returncode=0, stdout='', stderr=''),
    ))

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return next(responses)

    sleeps = []
    receipt = observer._archive_final_until_complete(
        '/remote/run', archive, plan, ssh_command='ssh test',
        sleep=sleeps.append, run=fake_run,
    )
    assert receipt['status'] == 'complete'
    assert receipt['attempt'] == 2
    assert sleeps == [observer.FINAL_ARCHIVE_RETRY_SLEEP_SECONDS]
    assert len(calls) == 2
    assert all('timeout' not in kwargs for _argv, kwargs in calls)
    assert all('--partial' in argv for argv, _kwargs in calls)
    assert all('--partial-dir=.rsync-partial' in argv for argv, _kwargs in calls)
    assert json.loads(
        (archive / observer.FINAL_ARCHIVE_RECEIPT_FILENAME).read_text()
    )['status'] == 'complete'

    # A service restart after completion is idempotent and does not launch a
    # third full-tree transfer.
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError('completed archive was transferred again')

    again = observer._archive_final_once(
        '/remote/run', archive, plan, ssh_command='ssh test', run=unexpected_run,
    )
    assert again['status'] == 'complete'


def test_single_public_arm_collects_and_attaches_attributed_metrics(tmp_path):
    from scripts.observe_opencode_eval15_pair import (
        collect_remote_vllm_metrics, attach_vllm_runtime_metrics,
    )

    plan, archive, _ = _runtime_metrics_fixture(tmp_path, arm='text')
    plan.update(public_eval_comparison=False, public_eval_single_arm=True,
                arms=[{'name': 'text'}])
    (archive / 'text' / 'GLOBAL_STARTED_UNIX').write_text('2000\n')
    payload = _remote_probe_response(plan, arm='text')
    calls = []

    def fake_ssh(argv, timeout):
        calls.append(argv)
        assert shlex.split(argv[-1])[-1] == 'text'
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr='')

    metrics = collect_remote_vllm_metrics(
        '/tmp/remote-run', plan, archive,
        ssh_base=['ssh', 'test-host'], ssh_runner=fake_ssh,
    )
    result = {'status': 'running', 'run_terminal': False, 'arms': {'text': {}}}
    projected = attach_vllm_runtime_metrics(
        result, plan, archive, tmp_path / 'control', probe_results=metrics,
    )
    assert len(calls) == 1
    assert metrics['text']['status'] == 'available'
    assert projected['arms']['text']['vllm_runtime_metrics']['generation_tokens_total'] == 31
    assert projected['status'] == 'running'
    assert projected['run_terminal'] is False


def test_reported_task_metrics_do_not_duplicate_queries_or_invent_missing_usage():
    from scripts.observe_opencode_eval15_pair import reported_task_metrics
    row = {'task_id': 'multiquery', 'seconds': 23.5, 'source_written': True,
           'training_ok_final': False,
           'stages': [{'model_result': {'usage': {'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120}}}]}
    result = reported_task_metrics([row, dict(row), {'task_id':'unmeasured','seconds':float('nan')}])
    assert result['multiquery']['tokens']['total'] == 120
    assert result['multiquery']['seconds'] == 23.5
    assert result['multiquery']['training_ok'] is False
    assert result['multiquery']['source_written'] is True
    assert result['unmeasured']['seconds'] is None
    assert result['unmeasured']['tokens_available'] is False
    assert result['unmeasured']['training_ok'] is None
