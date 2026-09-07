import copy
import pytest
from scripts.analyze_opencode_candidate_delivery import analyze


def fixture():
    solutions = {'a': [[[1]], [[2]]], 'b': [[[3]]]}
    tasks = []
    for tid, golds in solutions.items():
        tasks.append(dict(task_id=tid, protocol_clean=True, test_count=len(golds), seconds=1,
                          queries=[dict(test_index=i, gold=g, attempt_1=[[0]], attempt_2=None,
                                        code_final=g) for i, g in enumerate(golds)]))
    tasks[0]['queries'][0]['attempt_1'] = [[1]]
    return dict(state=dict(active=False, final=True, wall_seconds=100), tasks=tasks), solutions


def test_macro_weights_tasks_and_exposes_dropped_answers():
    payload, solutions = fixture()
    report = analyze(payload, solutions)
    assert report['summary']['delivered_points'] == .5
    assert report['summary']['oracle_points'] == 2
    assert report['summary']['selection_gap_points'] == 1.5
    assert report['deadline']['status'] == 'not_identifiable_from_this_snapshot'


def test_independent_labels_and_query_alignment_required():
    payload, solutions = fixture()
    broken = copy.deepcopy(payload)
    broken['tasks'][0]['queries'][0]['gold'] = [[9]]
    with pytest.raises(ValueError, match='independent solutions'):
        analyze(broken, solutions)
    payload['tasks'][0]['queries'].append(payload['tasks'][0]['queries'][0])
    with pytest.raises(ValueError, match='query manifest'):
        analyze(payload, solutions)


def test_unclean_candidate_cannot_contribute_strict_oracle():
    payload, solutions = fixture()
    payload['tasks'][1]['audit'] = {'solver_output_inspection_attempts': ['x']}
    assert analyze(payload, solutions)['summary']['strict_oracle_points'] == 1
