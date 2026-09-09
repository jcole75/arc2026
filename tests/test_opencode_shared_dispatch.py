import threading
import time
from types import SimpleNamespace

import pytest

from opencode_shared_slots import SharedSlotPool, SlotOwner
from opencode_shared_dispatch import dispatch_shared_jobs
import run_nvarc_opencode_fallback as harness


def pool(root, capacity=1):
    return SharedSlotPool(root, pool_id='experiment', capacity=capacity,
                          model_identity='model', server_fingerprint='a' * 64)


def test_peer_backfills_only_after_result_checkpoint(tmp_path):
    first_publishing = threading.Event()
    finish_checkpoint = threading.Event()
    peer_entered = threading.Event()
    errors = []

    def first_publish(*_):
        first_publishing.set()
        assert finish_checkpoint.wait(5)

    def run(arm, publish, evaluate):
        try:
            dispatch_shared_jobs(jobs=[{'task_id': arm}], endpoints=['endpoint'], pool=pool(tmp_path),
                owner={'run_id': 'run', 'arm': arm}, evaluate=evaluate, publish=publish)
        except BaseException as exc:
            errors.append(exc)

    a = threading.Thread(target=run, args=('a', first_publish, lambda *_: []))
    b = threading.Thread(target=run, args=('b', lambda *_: None, lambda *_: peer_entered.set() or []))
    a.start()
    assert first_publishing.wait(5)
    b.start()
    assert not peer_entered.wait(0.15)
    finish_checkpoint.set()
    a.join(5); b.join(5)
    assert not a.is_alive() and not b.is_alive()
    assert not errors
    assert peer_entered.is_set()


def test_failed_publication_aborts_before_release(tmp_path):
    p = pool(tmp_path)
    observed = []
    def publish(*_):
        raise OSError('disk full')
    def abort():
        lease = p.try_acquire(SlotOwner('probe', 'probe', 'probe'))
        observed.append(lease is None)
        if lease: lease.release()
    with pytest.raises(OSError, match='disk full'):
        dispatch_shared_jobs(jobs=[{'task_id': 'a'}], endpoints=['endpoint'], pool=p,
            owner={'run_id': 'run', 'arm': 'a'}, evaluate=lambda *_: [], publish=publish, abort=abort)
    assert observed == [True]
    with p.acquire(SlotOwner('probe', 'probe', 'probe'), deadline=time.monotonic() + 1):
        pass


def test_admission_deadline_does_not_truncate_admitted_task(tmp_path):
    completed = []
    def evaluate(job, _):
        time.sleep(0.1)
        return [job]
    dispatch_shared_jobs(jobs=[{'task_id': 'first'}, {'task_id': 'second'}], endpoints=['e'],
        pool=pool(tmp_path), owner={'run_id': 'run', 'arm': 'a'}, evaluate=evaluate,
        publish=lambda job, *_: completed.append(job['task_id']), stop_at=time.time() + 0.05)
    assert completed == ['first']


def test_disabled_identity_preserves_existing_resume_contract():
    assert harness.shared_slot_identity(SimpleNamespace()) == {}
    with pytest.raises(ValueError, match='require'):
        harness.shared_slot_identity(SimpleNamespace(shared_slot_capacity=15))


def test_harness_publishes_durable_timing_while_slot_is_held(monkeypatch, tmp_path):
    args = SimpleNamespace(shared_slot_pool=tmp_path/'slots', shared_slot_capacity=1,
        shared_slot_server_fingerprint='b'*64, shared_slot_run_id='run', shared_slot_arm='a',
        model_id='model', single_code_only=True, airv_mode='single', output=tmp_path/'submission.json',
        allow_unclean_protocol=False)
    fingerprint = 'b'*64
    probe = SharedSlotPool(args.shared_slot_pool, pool_id=fingerprint, capacity=1,
                          model_identity='model', server_fingerprint=fingerprint)
    row = {'task_id': 'a', 'test_index': 0, 'attempt_1': [[1]], 'attempt_2': [[1]],
           'audit': {'protocol_clean': True, 'task_grouped': True, 'shared_solver_across_test_inputs': True}}
    monkeypatch.setattr(harness, '_evaluate_job', lambda *_: [dict(row)])
    original = harness.publish_progress
    def publish(**kwargs):
        lease = probe.try_acquire(SlotOwner('probe', 'probe', 'probe'))
        assert lease is None
        return original(**kwargs)
    monkeypatch.setattr(harness, 'publish_progress', publish)
    challenges = {'a': {'train': [], 'test': [{'input': [[1]]}]}}
    baseline = {'a': [{'attempt_1': [[0]], 'attempt_2': [[0]]}]}
    slots = harness.classify_nvarc_slots(baseline, challenges)
    jobs = harness.build_opencode_jobs(slots, challenges)
    result = harness._run_shared_slot_jobs(args=args, challenges=challenges, jobs=jobs,
        endpoints=['e'], records=[], nvarc_submission=baseline, slot_report=slots,
        records_path=tmp_path/'records.json', metadata={}, stop_at=float('inf'))
    assert (tmp_path/'records.json').is_file()
    assert result[0]['shared_slot_timing']['active_seconds'] >= 0
