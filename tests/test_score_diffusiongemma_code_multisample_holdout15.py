from scripts.score_diffusiongemma_code_multisample_holdout15 import score_choices, select_verified


def test_first_two_distinct_training_verified_predictions_are_selected_without_labels():
    rows = [
        {'task_id': 'a', 'sample_index': 0, 'training_ok': False,
         'predictions': [[[9]]], 'source_sha256': 'wrong', 'elapsed_seconds_since_start': 1},
        {'task_id': 'a', 'sample_index': 1, 'training_ok': True,
         'predictions': [[[1]]], 'source_sha256': 'first', 'elapsed_seconds_since_start': 2},
        {'task_id': 'a', 'sample_index': 2, 'training_ok': True,
         'predictions': [[[1]]], 'source_sha256': 'duplicate', 'elapsed_seconds_since_start': 3},
        {'task_id': 'a', 'sample_index': 3, 'training_ok': True,
         'predictions': [[[2]]], 'source_sha256': 'second', 'elapsed_seconds_since_start': 4},
        {'task_id': 'a', 'sample_index': 4, 'training_ok': True,
         'predictions': [[[9]]], 'source_sha256': 'third', 'elapsed_seconds_since_start': 5},
    ]
    selected = select_verified(rows, ['a'])
    assert [entry['sample_index'] for entry in selected['a']] == [1, 3]
    assert score_choices(selected, {'a': [[[2]]]}, ['a']) == (0, 1)
