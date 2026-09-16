import pytest

from scripts.prepare_opencode_exposed_transfer30_20260915 import select


def task(n):
    return {'train': [{'input': [[n]], 'output': [[n]]}], 'test': [{'input': [[n]]}]}


def test_selection_excludes_aliases_and_is_order_independent():
    source = {str(i): task(i) for i in range(40)}
    source['current_alias'] = task(0)
    source['training_alias'] = task(1)
    current = {'0': source['0']}
    ids = select(source, current, {'1'})
    assert len(ids) == 30
    assert not set(ids) & {'0', '1', 'current_alias', 'training_alias'}
    assert ids == select(dict(reversed(list(source.items()))), current, {'1'})


def test_insufficient_distinct_tasks_fail_instead_of_relaxing_exclusions():
    with pytest.raises(ValueError, match='need 30'):
        select({str(i): task(0) for i in range(40)}, {}, set())
