from scripts.prepare_opencode_rescue_pair_trace_batch_20260915 import choose_targeted


def row(seconds, *, train=False, changed=True, rescue=True):
    return {
        'seconds': seconds,
        'no_write_rescue_ran': rescue,
        'solver_source_initial': 'stub',
        'solver_source_final': 'candidate' if changed else 'stub',
        'training_ok_final': train,
    }


def test_targeted_selection_is_deduplicated_and_score_blind():
    rows = {
        'long': row(100, train=True),
        'short': row(10, train=True),
        'failed': row(50, train=False),
        'other_pass': row(60, train=True),
        'no_rescue': row(1, train=True, rescue=False),
    }
    selected, gaps = choose_targeted(rows)
    assert [item['task_id'] for item in selected] == [
        'long', 'short', 'failed', 'other_pass',
    ]
    assert gaps == []


def test_missing_preregistered_category_is_a_gap_without_substitution():
    rows = {'only': row(10, train=True)}
    selected, gaps = choose_targeted(rows)
    assert [item['task_id'] for item in selected] == ['only']
    assert len(gaps) == 3
    assert all('no outcome-blind eligible' in gap['reason'] for gap in gaps)
