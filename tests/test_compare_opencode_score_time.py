import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import compare_opencode_score_time as score_time


def row(run, seconds, hits, *, task='arc_task'):
    return {'run_id': run, 'task_count': 1, 'query_count': 2,
            'task_rows': [{'task_id': task, 'query_count': 2, 'top2_hits': hits}],
            'elapsed_seconds_approx': seconds, 'top2_hits': hits,
            'labels_used_only_in_local_host_scorer': True}


def test_score_time_bounds_and_budget_do_not_count_late_cleanup(tmp_path):
    path = tmp_path / 'curve.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in
                            [row('control', 200, 0), row('control', 900, 1),
                             row('control', 1200, 2)]))
    curve = score_time.load_curve(path)
    result = score_time.summarize(curve, 1000, [500, 1000])
    assert result['last_in_budget_observed_top2_hits'] == 1
    assert result['first_reached_in_budget'] == [{'hits': 1, 'after_seconds': 200,
                                                  'by_seconds': 900}]
    assert result['horizons'][0]['observed_lower_hits'] == 0
    assert result['horizons'][0]['next_observed_upper_hits'] == 1
    assert result['horizons'][1]['observed_lower_hits'] == 1
    assert result['horizons'][1]['next_observed_upper_hits'] == 2


def test_rejects_changed_panel_or_regressing_scores(tmp_path):
    path = tmp_path / 'curve.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in
                              [row('run', 100, 1), row('run', 200, 0)]) + '\n')
    with pytest.raises(ValueError, match='nonmonotonic'):
        score_time.load_curve(path)
    path.write_text('\n'.join(json.dumps(r) for r in
                              [row('run', 100, 0), row('run', 200, 1, task='changed')]) + '\n')
    with pytest.raises(ValueError, match='task panel changed'):
        score_time.load_curve(path)
    with pytest.raises(ValueError, match='different task panels'):
        score_time.compare([row('a', 100, 0)], [row('b', 100, 0, task='changed')], 1000, [500])
