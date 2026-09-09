import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from arc_dashboard_records import source_delivery_state


def test_seeded_stub_is_not_generated_code_even_with_changed_comments():
    source = '# a comment\ndef transform(grid):\n    """Return a grid."""\n    raise NotImplementedError("implement transform(grid)")\n'
    assert source_delivery_state({'solver_source_final': source, 'training_ok_final': True}) == {
        'source_written': False, 'source_training_verified': False}
    assert not source_delivery_state({})['source_written']


def test_source_delivery_and_training_verification_are_separate():
    record = {'solver_source_final': 'def transform(grid):\n    return grid\n'}
    assert source_delivery_state(record) == {'source_written': True, 'source_training_verified': False}
    assert source_delivery_state(dict(record, training_ok_final=True))['source_training_verified']
    assert not source_delivery_state(dict(record, training_ok_final=False))['source_training_verified']
