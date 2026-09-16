"""Checkpoint captures survive later task returns without displacing them."""
from __future__ import annotations

import json

from scripts.opencode_passive_candidate_verification import projected_task_sha256
from scripts.opencode_passive_publication import overlay_passive_candidates
from scripts import run_nvarc_opencode_fallback as runner


TASK = {'train': [{'input': [[1]], 'output': [[2]]}], 'test': [{'input': [[3]]}]}
CHALLENGES = {'t': TASK}
NVARC = {'t': [{'attempt_1': [[0]], 'attempt_2': [[0]]}]}
SLOTS = runner.classify_nvarc_slots(NVARC, CHALLENGES, preserve_all_valid_candidates=True)


def capture(grid, *, source='a', task_hash=None, verified=4.0):
    source_hash = source * 64
    return {'task_id': 't', 'source_sha256': source_hash, 'session_id': 'session',
            'message_id': 'message-' + source, 'part_id': 'part-' + source,
            'fence_index': 0, 'boundary_kind': 'completed_message',
            'lifecycle_evidence': 'completed_message_in_live_stage',
            'message_completed_unix': 2.0,
            'observed_unix': 3.0,
            'receipt': {'source_sha256': source_hash,
                        'task_sha256': task_hash or projected_task_sha256(TASK),
                        'training_ok': True, 'status': 'verified',
                        'finished_unix': verified, 'model_feedback': False,
                        'query_answers_loaded': False, 'candidates': [grid]}}


def normal(first, second=None):
    return {'task_id': 't', 'task_group_id': 't', 'test_index': 0,
            'attempt_1': first, 'attempt_2': second,
            'audit': {'protocol_clean': True, 'task_grouped': True,
                      'shared_solver_across_test_inputs': True}}


def publish(tmp_path, records, bank):
    output = tmp_path / 'submission.json'
    record_path = tmp_path / 'records.json'
    runner.publish_progress(records=records, nvarc_submission=NVARC,
        challenges=CHALLENGES, slot_report=SLOTS, output_path=output,
        records_path=record_path, metadata={}, require_clean_protocol=True,
        passive_candidates=bank, passive_cutoff_unix=10.0)
    return json.loads(output.read_text()), json.loads(record_path.read_text())


def test_capture_is_journaled_separately_and_later_normal_answer_wins(tmp_path):
    bank = [capture([[4]])]
    provisional, stored = publish(tmp_path, [], bank)
    assert provisional['t'][0] == {'attempt_1': [[4]], 'attempt_2': [[0]]}
    assert stored['records'] == [] and stored['passive_candidates'] == bank

    merged, stored = publish(tmp_path, [normal([[5]])], bank)
    assert merged['t'][0] == {'attempt_1': [[5]], 'attempt_2': [[4]]}
    assert stored['passive_candidates'] == bank
    merged, stored = publish(tmp_path, [normal([[5]], [[6]])], bank)
    assert merged['t'][0] == {'attempt_1': [[5]], 'attempt_2': [[6]]}
    assert stored['passive_candidates'] == bank


def test_capture_after_normal_return_fills_only_remaining_slot(tmp_path):
    merged, _ = publish(tmp_path, [normal([[5]])], [capture([[4]])])
    assert merged['t'][0] == {'attempt_1': [[5]], 'attempt_2': [[4]]}


def test_real_zero_grid_remains_distinct_from_placeholder_with_two_captures():
    base, _ = runner.merge_nvarc_with_opencode(NVARC, [], CHALLENGES, SLOTS)
    merged, stats = overlay_passive_candidates(base,
        [capture([[0]], source='a'), capture([[7]], source='b')],
        CHALLENGES, SLOTS, cutoff_unix=10)
    assert merged['t'][0] == {'attempt_1': [[0]], 'attempt_2': [[7]]}
    assert stats['filled_attempt_1'] == stats['filled_attempt_2'] == 1


def test_wrong_task_binding_and_late_verification_are_rejected():
    base, _ = runner.merge_nvarc_with_opencode(NVARC, [], CHALLENGES, SLOTS)
    wrong = capture([[4]], task_hash='f'*64)
    late = capture([[5]], source='b', verified=11)
    merged, stats = overlay_passive_candidates(base, [wrong, late],
        CHALLENGES, SLOTS, cutoff_unix=10)
    assert merged == base
    assert stats['eligible_events'] == 0 and stats['rejected_events'] == 2
