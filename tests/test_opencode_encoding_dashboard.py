import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location('encoding_dashboard', Path(__file__).parents[1] / 'scripts/serve_opencode_encoding_dashboard.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_scores_hidden_until_matching_assessment_exists(tmp_path):
    panel = tmp_path / 'development'
    panel.mkdir()
    scores = panel / 'scores.json'
    scores.write_text(json.dumps({'labels_used_only_after_all_arms_frozen': True,
                                 'panel': 'development', 'results': {}}))
    assert module.score_view(tmp_path, 'development') is None
    assessment = {'status': 'ENCODING_STAGE_ASSESSED', 'panel': 'development',
                  'scores_sha256': 'wrong', 'selected_encoding': None, 'candidate_results': {}}
    (panel / 'assessment.json').write_text(json.dumps(assessment))
    assert module.score_view(tmp_path, 'development') is None
    assessment['scores_sha256'] = hashlib.sha256(scores.read_bytes()).hexdigest()
    (panel / 'assessment.json').write_text(json.dumps(assessment))
    assert module.score_view(tmp_path, 'development') is not None


@pytest.mark.parametrize('panel', ['development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval'])
def test_task_detail_does_not_read_labels_before_assessment(monkeypatch, panel):
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='{"records": []}'))
    monkeypatch.setattr(module, 'score_view', lambda *a: None)
    def forbidden_read(path):
        raise AssertionError('A pending stage must never open solutions')
    monkeypatch.setattr(module, 'read', forbidden_read)
    assert module.task_detail(panel, 'digits-r0', '6e82a1ae')['gold'] is None


def test_task_detail_rejects_untrusted_paths():
    with pytest.raises(ValueError):
        module.task_detail('development', '../digits-r0', '6e82a1ae')


def test_official_equivalents_weight_tasks_equally():
    solutions = {'a': [[[1]], [[2]]], 'b': [[[3]]]}
    submission = {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': None, 'attempt_2': [[2]]}],
                  'b': [{'attempt_1': None, 'attempt_2': None}]}
    result = module.official_equivalents(submission, solutions, ['a', 'b'])
    assert result['top1'] == .25  # Half of task a, zero of task b.
    assert result['top2'] == .5
    assert module.official_equivalents({}, solutions, ['a', 'b'])['top2'] == 0


def test_live_scoring_only_scores_completed_tasks(monkeypatch):
    monkeypatch.setattr(module, 'read', lambda p: {'a': [[[1]]], 'b': [[[2]]]})
    arm = {'tasks': [
        {'task_id': 'a', 'phase': 'complete', 'committed_predictions': [{'attempt_1': [[1]], 'attempt_2': None}]},
        {'task_id': 'b', 'phase': 'code', 'committed_predictions': None}]}
    module.score_completed_tasks(arm, 'training')
    assert arm['tasks'][0]['test_top1'] == 1
    assert 'test_top1' not in arm['tasks'][1]
    assert arm['live_scores']['top1'] == .5
    assert arm['tasks'][0]['committed_predictions'][0]['attempt_1'] == [[1]]


def test_consensus_ensemble_votes_without_using_labels_for_selection(monkeypatch):
    monkeypatch.setattr(module, 'read', lambda p: {'a': [[[1]]], 'b': [[[2]]]})
    def arm(name, a, b):
        return {'name': name, 'elapsed_seconds': 600, 'tasks': [
            {'task_id': 'a', 'phase': 'complete', 'committed_predictions': [{'attempt_1': a, 'attempt_2': None}]},
            {'task_id': 'b', 'phase': 'complete', 'committed_predictions': [{'attempt_1': b, 'attempt_2': None}]},
        ]}
    result = module.score_consensus_ensemble({'arms': [
        arm('x', [[1]], [[0]]), arm('y', [[1]], [[2]]), arm('z', [[0]], [[2]])]})
    assert result['top1_points'] == 2
    assert result['top2_points'] == 2
    assert result['oracle_union_points'] == 2
    assert result['completed_task_attempts'] == 6
    assert result['task_attempts_per_hour'] == 36


def test_stage_tokens_do_not_double_count_multi_query_tasks():
    spec = importlib.util.spec_from_file_location('encoding_collector', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    record = {'stages': [{'model_result': {'usage': {'steps': 1, 'input_tokens': 100, 'output_tokens': 20}}}]}
    assert collector.recorded_tokens([record, record])['total'] == 120
    assert collector.recorded_tokens([]) is None
    assert collector.recorded_tokens([{'stages': []}]) is None


def test_outer_airv_stats_report_attempts_refill_queues_and_tokens():
    spec = importlib.util.spec_from_file_location('encoding_collector_outer', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    record = {'stages': [{'model_result': {'usage': {'input_tokens': 100, 'output_tokens': 20}}}]}
    payload = {'metadata': {
        'outer_airv_attempts': [
            {'training_verified': False, 'raw_records': [record, record]},
            {'training_verified': True, 'raw_records': [record]},
        ],
        'outer_airv_completion': {
            'tasks_with_verified_candidate': ['a'], 'high_priority_queued': 7,
            'diversity_queued': 3, 'active_workers': 15,
        },
    }}
    result = collector.outer_airv_stats(payload, 16, running=True)
    assert result['attempt_count'] == 2
    assert result['training_verified_attempt_count'] == 1
    assert result['active_workers_after_refill'] == 16
    assert result['high_priority_queued'] == 7
    assert result['tokens']['total'] == 240
    assert result['tokens']['per_reported_attempt'] == 120
    initial = collector.outer_airv_stats({}, 16, running=True)
    assert initial['attempt_count'] == 0
    assert initial['active_workers_after_refill'] == 16


def test_outer_airv_ensemble_uses_sample_counts(monkeypatch):
    monkeypatch.setattr(module, 'score_consensus_ensemble', lambda *a, **k: {
        'elapsed_seconds': 600, 'completed_task_attempts': 1,
    })
    result = module.score_outer_airv_ensemble({'arms': [
        {'outer_airv': {'attempt_count': 4, 'training_verified_attempt_count': 1,
                        'active_workers_after_refill': 16, 'high_priority_queued': 7,
                        'diversity_queued': 2,
                        'tokens': {'total': 400, 'reported_attempts': 4}}},
        {'outer_airv': {'attempt_count': 6, 'training_verified_attempt_count': 2,
                        'active_workers_after_refill': 15, 'high_priority_queued': 5,
                        'diversity_queued': 3,
                        'tokens': {'total': 900, 'reported_attempts': 6}}},
    ]})
    assert result['completed_task_attempts'] == 10
    assert result['training_verified_attempts'] == 3
    assert result['task_attempts_per_hour'] == 60
    assert result['active_workers'] == 31
    assert result['tokens_per_reported_attempt'] == 130


def test_viewer_scores_use_last_snapshot_within_official_cutoff(tmp_path):
    stage = tmp_path / 'development'
    arm = stage / 'digits-r0'
    observations = arm / 'publication_observations'
    observations.mkdir(parents=True)
    hashes = {}
    def artifact(path, value):
        path.write_text(json.dumps(value))
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    solutions = tmp_path / 'solutions.json'
    artifact(solutions, {'a': [[[1]], [[2]]], 'b': [[[3]]]})
    artifact(arm / 'panel.json', {'dev_task_ids': ['a', 'b']})
    for name, when, submission in [
        ('01', 3599, {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': None, 'attempt_2': [[2]]}], 'b': [{'attempt_1': None, 'attempt_2': None}]}),
        ('02', 3601, {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': [[2]], 'attempt_2': None}], 'b': [{'attempt_1': [[3]], 'attempt_2': None}]})]:
        artifact(observations / (name + '.submission.json'), submission)
        artifact(observations / (name + '.receipt.json'), {'observed_unix': when})
    scores = stage / 'scores.json'
    artifact(scores, {'labels_used_only_after_all_arms_frozen': True, 'panel': 'development',
        'results': {'digits-r0': [{'cutoff_seconds': 3600, 'task_macro': .5}]},
        'source_sha256': dict(hashes), 'solutions_path': str(solutions),
        'arm_metadata': {'digits-r0': {'global_started_unix': 0}}})
    artifact(stage / 'assessment.json', {'status': 'ENCODING_STAGE_ASSESSED', 'panel': 'development',
        'scores_sha256': hashes[str(scores)], 'selected_encoding': None, 'candidate_results': {}})
    result = module.score_view(tmp_path, 'development')['results']['digits-r0'][0]
    assert result['top1'] == .25 and result['top2'] == .5
