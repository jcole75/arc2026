import pytest

from scripts import report_opencode_c15_task_allocation_pair_20260915 as report


def run(run_id, *, panel='panel', seconds=3600, top2=0, rows=None):
    return {
        'run_id': run_id,
        'panel_sha256': panel,
        'task_rows': rows or {},
        'top1_correct_outputs': top2,
        'top2_correct_outputs': top2,
        'official_top1_points': float(top2),
        'official_top2_points': float(top2),
        'complete_tasks': sum(bool(row.get('complete')) for row in (rows or {}).values()),
        'charged_seconds': seconds,
    }


def test_pair_row_uses_random_minus_challenge_and_full_task_map(monkeypatch):
    monkeypatch.setattr(report, 'summarize_curve', lambda root, run_id: [{'run_id': run_id}])
    monkeypatch.setattr(report, 'deadline_audit', lambda run_id: {'run_id': run_id})
    challenge_rows = {
        'returned': {'query_count': 2, 'complete': True, 'top2_hits': 1},
        'censored': {'query_count': 3, 'complete': False, 'top2_hits': 0},
    }
    random_rows = {
        'returned': {'query_count': 2, 'complete': True, 'top2_hits': 2},
        'censored': {'query_count': 3, 'complete': True, 'top2_hits': 3},
    }
    challenge = run('challenge', seconds=3600, top2=1, rows=challenge_rows)
    random = run('random', seconds=1800, top2=5, rows=random_rows)

    value = report.pair_row(17, random, challenge, 'random')

    delta = value['delta_treatment_minus_challenge']
    assert delta['top2_correct_outputs'] == 4
    assert delta['top2_correct_outputs_per_charged_hour'] == pytest.approx(9.0)
    assert value['task_official_point_contributions'] == {
        'censored': 1.0,
        'returned': 0.5,
    }
    assert value['matched_elapsed_observations']['treatment'] == [{'run_id': 'random'}]


def test_pair_row_rejects_panel_or_query_mismatch(monkeypatch):
    monkeypatch.setattr(report, 'summarize_curve', lambda root, run_id: [])
    monkeypatch.setattr(report, 'deadline_audit', lambda run_id: {})
    rows = {'task': {'query_count': 2, 'complete': True, 'top2_hits': 1}}
    with pytest.raises(RuntimeError, match='paired panel mismatch'):
        report.pair_row(18, run('random', panel='a', rows=rows),
                        run('challenge', panel='b', rows=rows), 'reverse_random')

    mismatched = {'task': {'query_count': 3, 'complete': True, 'top2_hits': 1}}
    with pytest.raises(RuntimeError, match='query denominator mismatch'):
        report.pair_row(18, run('random', rows=mismatched),
                        run('challenge', rows=rows), 'reverse_random')


def test_pooled_rate_charges_actual_time_and_token_sum_requires_complete_data():
    rows = {'task': {'query_count': 1, 'complete': True, 'top2_hits': 1}}
    first = run('first', seconds=1800, top2=2, rows=rows)
    second = run('second', seconds=3600, top2=1, rows=rows)
    assert report.pooled_rate([first, second], 'top2_correct_outputs') == pytest.approx(2.0)

    first['total_tokens'] = 10
    second['total_tokens'] = 20
    assert report.complete_token_sum([first, second], 'total_tokens') == 30
    second['total_tokens'] = None
    assert report.complete_token_sum([first, second], 'total_tokens') is None
