from audit_rlm_candidate_timing import SEEDED_STUB_SHA256, summarize


def test_task_deduplication_and_stub_exclusion():
    row = {'task_id': 'fixture', 'seconds': 102, 'stages': [
        {'name': 'solver', 'seconds': 101, 'model_result': {
            'stop_reason': 'validated_watch', 'training_snapshot_journal': [
                {'solver_sha256': SEEDED_STUB_SHA256, 'elapsed_seconds': 1, 'passed': False},
                {'solver_sha256': 'candidate-a', 'elapsed_seconds': 80, 'passed': False},
                {'solver_sha256': 'candidate-b', 'elapsed_seconds': 100, 'passed': True}]}}]}
    result = summarize({'records': [row, row]})
    assert result['task_count'] == 1
    assert result['median_first_nonstub_validation_seconds'] == 80
    assert result['max_post_pass_tail_upper_bound_seconds'] == 2
    assert result['tasks'][0]['nonstub_versions_validated'] == 2


def test_missing_pass_is_not_a_zero_delay():
    result = summarize({'records': [{'task_id': 'fixture', 'seconds': 90,
        'stages': [{'name': 'solver', 'seconds': 90, 'model_result': {}}]}]})
    assert result['training_passes_observed'] == 0
    assert result['max_post_pass_tail_upper_bound_seconds'] is None
