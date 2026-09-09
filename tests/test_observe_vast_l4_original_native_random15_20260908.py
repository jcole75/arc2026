import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time


def load_module():
    path = Path(__file__).parents[1] / 'scripts/observe_vast_l4_original_native_random15_20260908.py'
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('observe_native_l4', path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fixture(tmp_path, *, bound_sha=None, duplicate=True):
    module = load_module()
    control = tmp_path / 'control'
    archive = tmp_path / 'archive'
    bundle = control / 'bundle'
    pilot = archive / 'pilot'
    bundle.mkdir(parents=True)
    pilot.mkdir(parents=True)
    task = {
        'train': [{'input': [[0]], 'output': [[1]]}],
        'test': [{'input': [[2]]}, {'input': [[4]]}],
    }
    challenge_path = bundle / 'challenges.json'
    challenge_path.write_text(json.dumps({'abc12345': task}, separators=(',', ':')))
    challenge_sha = module._sha256_bytes(challenge_path.read_bytes())
    canonical_challenge_sha = module._sha256_bytes(module._json_bytes({'abc12345': task}))
    submission = {'abc12345': [
        {'attempt_1': [[3]], 'attempt_2': None},
        {'attempt_1': [[5]], 'attempt_2': None},
    ]}
    submission_sha = module._sha256_bytes(module._json_bytes(submission))
    stage = {'name': 'solver', 'model_result': {
        'usage': {'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12},
        'usage_accounting': {'scope': 'full_generation',
                             'interrupted_generation_tokens_included': True},
    }}
    first = {'task_id': 'abc12345', 'test_index': 0, 'attempt_1': [[3]],
             'attempt_2': None, 'seconds': 4, 'stages': [stage],
             'training_ok_final': True, 'solver_source_final': 'def transform(grid): return grid'}
    second = dict(first, test_index=1, attempt_1=[[5]]) if duplicate else dict(
        first, test_index=1, attempt_1=[[5]], stages=[dict(stage, name='solver-2')], seconds=3,
    )
    records = {
        'metadata': {
            'last_checkpoint_submission_sha256': submission_sha,
            'resume_manifest': {'challenges_sha256': bound_sha or canonical_challenge_sha},
        },
        'records': [first, second],
    }
    (pilot / 'submission.json').write_text(json.dumps(submission))
    (pilot / 'records.json').write_text(json.dumps(records))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/arc-agi-2_evaluation_solutions.json').write_text(
        json.dumps({'abc12345': [[[3]], [[5]]]})
    )
    (archive / 'STARTED').write_text(str(time.time()))
    (archive / 'CONTROLLER_STATUS.json').write_text(json.dumps({
        'status': 'running', 'observed_unix': time.time(),
        'pids': {'controller': 1}, 'exit_codes': {},
    }))
    plan = {
        'run_id': module.RUN_ID, 'status': 'running',
        'remote': {'root': '/workspace/l4-v530-original-native-random15-20260908-v3'},
        'challenge_sha256': challenge_sha, 'task_count': 1, 'query_count': 2,
    }
    (control / 'PLAN.json').write_text(json.dumps(plan))
    module.ROOT = tmp_path
    module.CONTROL = control
    module.ARCHIVE = archive
    module.FALLBACK_CHALLENGES = challenge_path
    return module, control, archive, plan, challenge_sha


def ok_runner(command):
    if command and command[0] == 'ssh':
        return SimpleNamespace(returncode=0, stdout='running:1\n', stderr='')
    return SimpleNamespace(returncode=0, stdout='', stderr='')


def test_native_sync_uses_immutable_checkpoint_and_deduplicates_multiquery_runtime(tmp_path):
    module, control, archive, plan, _sha = fixture(tmp_path)
    (archive / 'CLOCK.json').write_text(json.dumps({'run_origin_unix': 1.0}))
    health = module.sync_once(control=control, archive=archive, runner=ok_runner,
                              observed_unix=100.0)

    assert health['status'] == 'running'
    assert health['checkpoint_count'] == 1
    assert health['budget_seconds'] == 3600
    live = json.loads((control / 'LIVE_STATUS.json').read_text())
    assert live['status'] == 'running'
    arm = live['arms'][0]
    assert arm['complete'] == 1
    assert arm['top1'] == 1.0
    assert arm['top2'] == 1.0
    assert arm['official_top1_points'] == 1.0
    assert arm['points_per_startup_inclusive_hour'] is not None
    # The fixture only contains seeded source text and omits the explicit
    # evaluator delivery bit; it must not count as a delivered solver.
    assert arm['source_delivered'] == 0
    assert live['rows'][0]['top1_points'] == 1.0
    assert live['rows'][0]['top2_points'] == 1.0
    assert live['rows'][0]['official_top2_points'] == 1.0
    # The two query rows share one native execution, so seconds/tokens count once.
    assert live['rows'][0]['seconds'] == 4
    assert arm['tokens']['total'] == 12
    assert live['rows'][0]['token_usage_incomplete'] is False
    receipts = list((archive / module.CHECKPOINT_DIRNAME).glob('*.receipt.json'))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt['checkpoint_id'] == health['checkpoint_id']
    assert receipt['records_sha256']
    assert live['checkpoint_curve']['directory'].endswith(module.CHECKPOINT_DIRNAME)


def test_native_sync_rejects_stale_challenge_binding_without_checkpoint(tmp_path):
    module, control, archive, _plan, _sha = fixture(tmp_path, bound_sha='0' * 64)
    health = module.sync_once(control=control, archive=archive, runner=ok_runner)

    assert health['status'] == 'running'
    assert 'binding mismatch' in health['candidate_rejection']
    assert health['checkpoint_count'] == 0
    live = json.loads((control / 'LIVE_STATUS.json').read_text())
    assert live['arms'][0]['top2'] is None
    assert not (archive / module.CHECKPOINT_DIRNAME).exists()


def test_native_sync_requires_registered_remote_root_and_does_not_use_stale_v2(tmp_path):
    module, control, archive, _plan, _sha = fixture(tmp_path)
    called = []

    def runner(command):
        called.append(command)
        return ok_runner(command)

    health = module.sync_once(control=control, archive=archive,
                              remote_root='/workspace/l4-v530-original-native-random15-20260908-v2',
                              runner=runner)

    assert health['status'] == 'registration_mismatch'
    assert called == []
    assert health['registered_remote_root'].endswith('-v3')


def test_native_state_marks_stale_started_run_unknown(tmp_path):
    module = load_module()
    archive = tmp_path / 'archive'
    archive.mkdir()
    (archive / 'STARTED').write_text('1780000000')
    (archive / 'CONTROLLER_STATUS.json').write_text(json.dumps({
        'status': 'running', 'observed_unix': time.time() - 120,
        'pids': {'controller': 1}, 'exit_codes': {},
    }))

    status, detail = module._state(archive)

    assert status == 'unknown'
    assert detail['stale'] is True


def test_native_state_uses_read_only_registered_controller_pid_probe(tmp_path):
    module = load_module()
    archive = tmp_path / 'archive'
    archive.mkdir()
    (archive / 'DISPATCHED').write_text('1')

    def running_probe(command):
        return SimpleNamespace(returncode=0, stdout='running:35507\n', stderr='')

    probe = module._remote_controller_probe(
        remote_host='root@example', remote_port=40124,
        ssh_key='/tmp/key', remote_root='/workspace/native-v3',
        runner=running_probe,
    )
    status, detail = module._state(archive, controller_probe=probe)
    assert probe['status'] == 'running'
    assert status == 'running'
    assert detail['pid'] == '35507'


def test_native_state_keeps_terminal_unknown_when_registered_pid_probe_fails(tmp_path):
    module = load_module()
    archive = tmp_path / 'archive'
    archive.mkdir()
    (archive / 'CONTROLLER_STATUS.json').write_text(json.dumps({
        'status': 'running', 'observed_unix': time.time(),
        'pids': {'controller': 35507}, 'exit_codes': {},
    }))
    probe = {'status': 'unknown', 'source': 'remote_controller_pid_probe',
             'probe_returncode': 4, 'stale': True}

    status, detail = module._state(archive, controller_probe=probe)

    assert status == 'unknown'
    assert detail['terminal_status'] == 'unknown'
    assert detail['liveness'] == 'remote_controller_pid_probe_failed'


def test_native_snapshot_is_offline_projection_without_remote_liveness(tmp_path):
    module, control, archive, _plan, _sha = fixture(tmp_path)
    # Seed a record/checkpoint, then ask the local-only path.  The fresh local
    # heartbeat must not turn this archive projection into a live claim.
    module.sync_once(control=control, archive=archive, runner=ok_runner,
                     observed_unix=100.0)
    snapshot = module.snapshot()

    assert snapshot['status'] == 'synced'
    assert snapshot['terminal_status'] == 'unknown'
    assert snapshot['liveness'] == 'local_archive_projection'
    assert snapshot['source']['liveness'] == 'local_archive_projection'


def test_native_interim_checkpoint_exposes_banked_but_not_official_rate(tmp_path):
    module, control, archive, _plan, _sha = fixture(tmp_path)
    # The fixture's first checkpoint is made final by the complete candidate.
    # Change only the immutable curve view to exercise the projection rule;
    # this mirrors an in-flight checkpoint whose full-denominator points are
    # useful for progress but whose terminal score is not yet known.
    module.sync_once(control=control, archive=archive, runner=ok_runner,
                     observed_unix=100.0)
    (archive / 'CLOCK.json').write_text(json.dumps({'run_origin_unix': 1.0}))
    live_path = control / 'LIVE_STATUS.json'
    # Projection is tested directly by replacing the curve's score status;
    # no score or label is sent to the remote run.
    original_curve = module.checkpoint_curve
    def interim_curve(directory):
        curve = original_curve(directory)
        if curve.get('latest'):
            curve['latest'] = dict(curve['latest'], score_status='interim')
        return curve
    module.checkpoint_curve = interim_curve
    module.sync_once(control=control, archive=archive, runner=ok_runner,
                     observed_unix=101.0)
    projected = json.loads(live_path.read_text())['arms'][0]
    assert projected['banked_points_per_startup_inclusive_hour'] is not None
    assert projected['points_per_startup_inclusive_hour'] is None


def test_native_source_delivery_requires_explicit_nonstub_record_bit():
    module = load_module()
    valid = {
        'source_written': True,
        'solver_source_final': 'def transform(grid):\n    return grid\n',
    }
    stub = {
        'source_written': True,
        'solver_source_final': (
            'def transform(grid):\n'
            '    raise NotImplementedError("implement transform(grid)")\n'
        ),
    }
    seeded_only = dict(valid, source_written=False)
    assert module._record_source_delivered(valid) is True
    assert module._record_source_delivered(stub) is False
    assert module._record_source_delivered(seeded_only) is False


def test_native_clock_origin_wins_over_dispatch_markers_and_preserves_legacy_receipt(tmp_path):
    module, control, archive, _plan, _sha = fixture(tmp_path)
    legacy = archive / module.LEGACY_CHECKPOINT_DIRNAME
    legacy.mkdir(parents=True)
    legacy_receipt = legacy / 'legacy-clock.receipt.json'
    legacy_receipt.write_text('legacy immutable evidence\n')
    (archive / 'CLOCK.json').write_text(json.dumps({
        'schema': 'opencode-l4-native-cold-clock-v1',
        'run_origin_unix': 90.0,
    }))
    (archive / 'PUBLIC_CLOCK.json').write_text(json.dumps({
        'schema': 'opencode-l4-native-public-clock-v1',
        'run_origin_unix': 90.0,
        'dispatch_unix': 100.0,
        'startup_inclusive_seconds': 1.0,
    }))
    (archive / 'PUBLIC_STARTED_UNIX').write_text('100.0')
    (archive / 'GLOBAL_STARTED_UNIX').write_text('100.0')

    health = module.sync_once(control=control, archive=archive, runner=ok_runner,
                              observed_unix=200.0)

    assert health['status'] == 'running'
    assert health['clock_origin_unix'] == 90.0
    assert health['dispatch_unix'] == 100.0
    assert health['legacy_clock_conflict'] is True
    corrected = list((archive / module.CHECKPOINT_DIRNAME).glob('*.receipt.json'))
    assert len(corrected) == 1
    receipt = json.loads(corrected[0].read_text())
    assert receipt['started_unix'] == 90.0
    assert receipt['startup_inclusive_elapsed_seconds'] == 110.0
    assert legacy_receipt.read_text() == 'legacy immutable evidence\n'
    live = json.loads((control / 'LIVE_STATUS.json').read_text())
    clock = live['arms'][0]['clock']
    assert clock['run_origin_unix'] == 90.0
    assert clock['dispatch_unix'] == 100.0
    assert clock['startup_inclusive_seconds'] == 110.0
    assert 'not generation time' in clock['elapsed_basis']
    assert live['source']['legacy_clock_conflict'] is True
