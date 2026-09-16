from scripts.report_opencode_c15_rescue_replications_20260915 import (
    combine_mechanism_breakdowns,
    combined_rate,
    delta,
    pair_row,
)


def run(run_id, hits, points, seconds, task_hits):
    return {
        'run_id': run_id,
        'panel_sha256': 'panel',
        'top2_correct_outputs': hits,
        'official_top2_points': points,
        'complete_tasks': 30,
        'charged_seconds': seconds,
        'task_rows': {
            task_id: {'query_count': count, 'top2_hits': task_top2}
            for task_id, (count, task_top2) in task_hits.items()
        },
    }


def test_pair_row_uses_treatment_minus_control_direction():
    treatment = run('t', 3, 2.5, 3600, {'a': (2, 1), 'b': (1, 1)})
    control = run('c', 1, 1.0, 1800, {'a': (2, 0), 'b': (1, 1)})
    row = pair_row(7, 'treatment', treatment, 'control', control)
    assert row['delta_treatment_minus_control'] == {
        'top2_correct_outputs': 2,
        'official_top2_points': 1.5,
        'complete_tasks': 0,
        'charged_seconds': 1800,
        'top2_correct_outputs_per_charged_hour': 1.0,
        'official_top2_points_per_charged_hour': 0.5,
    }
    assert row['task_official_point_contributions'] == {'a': 0.5, 'b': 0.0}


def test_combined_rate_uses_total_outputs_over_total_charged_time():
    first = run('a', 5, 4.0, 3600, {'a': (1, 1)})
    second = run('b', 1, 1.0, 1800, {'a': (1, 1)})
    assert combined_rate([first, second], 'top2_correct_outputs') == 4.0


def test_delta_keeps_time_and_coverage_costs():
    treatment = run('t', 2, 2.0, 3600, {'a': (1, 1)})
    treatment['complete_tasks'] = 10
    control = run('c', 1, 1.0, 1800, {'a': (1, 0)})
    control['complete_tasks'] = 20
    assert delta(treatment, control) == {
        'top2_correct_outputs': 1,
        'official_top2_points': 1.0,
        'complete_tasks': -10,
        'charged_seconds': 1800,
        'top2_correct_outputs_per_charged_hour': 0.0,
        'official_top2_points_per_charged_hour': 0.0,
    }


def test_combine_mechanism_breakdowns_sums_only_integer_counters():
    runs = [
        {'mechanism_task_breakdown': {
            'returned_tasks': 2, 'censored_or_missing_tasks': 1,
            'returned_task_categories': {
                'rescue': {'tasks': 2, 'top2_correct_outputs': 1,
                           'note': 'not additive'},
            },
        }},
        {'mechanism_task_breakdown': {
            'returned_tasks': 1, 'censored_or_missing_tasks': 2,
            'returned_task_categories': {
                'rescue': {'tasks': 1, 'top2_correct_outputs': 1,
                           'note': 'also ignored'},
                'primary': {'tasks': 1, 'top2_correct_outputs': 0},
            },
        }},
    ]
    result = combine_mechanism_breakdowns(runs)
    assert result['returned_tasks'] == 3
    assert result['censored_or_missing_tasks'] == 3
    assert result['returned_task_categories']['rescue'] == {
        'tasks': 3, 'top2_correct_outputs': 2,
    }
    assert result['returned_task_categories']['primary']['tasks'] == 1
