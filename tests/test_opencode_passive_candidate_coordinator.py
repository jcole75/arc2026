"""A passive host verifier must not write or interrupt the model stage."""
from __future__ import annotations

import hashlib
import time

from scripts.opencode_passive_candidate_coordinator import PassiveCandidateCoordinator
from scripts.opencode_passive_publication import overlay_passive_candidates


SOURCE = b'def transform(grid): return grid\n'
SHA = hashlib.sha256(SOURCE).hexdigest()
TASK = {'train': [{'input': [[1]], 'output': [[1]]}], 'test': [{'input': [[2]]}]}


def _event(now: float) -> dict:
    return {'source_sha256': SHA, 'message_id': 'msg-a', 'session_id': 'ses-a',
            'part_id': 'part-a', 'fence_index': 0,
            'boundary_kind': 'completed_message',
            'lifecycle_evidence': 'completed_message_in_live_stage',
            'message_completed_unix': now-0.1, 'observed_unix': now}


def test_real_candidate_reaches_single_writer_bank_then_eligible_overlay(tmp_path):
    now = time.time()
    coordinator = PassiveCandidateCoordinator(
        challenges={'abc12345': TASK}, scratch_parent=tmp_path,
        cutoff_unix=now+10, max_workers=1, max_events=10,
        timeout_seconds=5,
    )
    try:
        sink = coordinator.sink_for_task('abc12345')
        sink(SOURCE, _event(now))
        sink(SOURCE, _event(now))
        for _ in range(100):
            if coordinator.drain():
                break
            time.sleep(0.01)
        assert len(coordinator.bank) == 1
        assert coordinator.stats['duplicate'] == 1
        assert coordinator.bank[0]['receipt']['fixture_re_materialized'] is True
        baseline={'abc12345': [{'attempt_1': [[0]], 'attempt_2': [[0]]}]}
        slots={'abc12345': [{'empty': ['attempt_1', 'attempt_2'], 'kept': []}]}
        merged, stats = overlay_passive_candidates(
            baseline, coordinator.bank, {'abc12345': TASK}, slots,
            cutoff_unix=now+10,
        )
        assert stats['eligible_events'] == 1
        assert merged['abc12345'][0]['attempt_1'] == [[2]]
        assert baseline['abc12345'][0]['attempt_1'] == [[0]]
    finally:
        coordinator.close()


def test_cutoff_and_bad_event_do_not_reach_verifier(tmp_path):
    now=[1.0]
    seen=[]
    def verifier(*args, **kwargs):
        seen.append(args)
        raise AssertionError('should not run')
    coordinator=PassiveCandidateCoordinator(
        challenges={'abc12345': TASK},scratch_parent=tmp_path,
        cutoff_unix=2,max_workers=1,max_events=10,timeout_seconds=1,
        verifier=verifier,clock=lambda:now[0],
    )
    try:
        sink=coordinator.sink_for_task('abc12345')
        sink(SOURCE,{**_event(1), 'source_sha256':'bad'})
        coordinator.drain()
        now[0]=2
        sink(SOURCE,_event(1))
        coordinator.drain()
        assert not seen and not coordinator.bank
        assert coordinator.stats['rejected']==2
    finally:
        coordinator.close()
