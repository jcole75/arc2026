import copy
import json

import pytest

from scripts.compare_opencode_stagealigned_controls import attempt_summary, compare, load_arm, sha


def test_counts_attempted_tasks_separately_and_deduplicates_query_usage():
    stage = {'name': 'pseudocode_prepass', 'model_result': {'model_id': 'base',
             'usage': {'prompt_tokens': 10, 'completion_tokens': 20}}}
    raw = {'stages': [stage]}
    payload = {'records': [{'task_id': 'a'}, {'task_id': 'a'}], 'metadata': {
        'outer_airv_attempts': [
            {'task_id': 'a', 'training_verified': True, 'finished_unix': 105,
             'raw_records': [raw, copy.deepcopy(raw)]},
            {'task_id': 'b', 'training_verified': False, 'finished_unix': 112,
             'raw_records': [raw]}]}}
    report = attempt_summary(payload, ['a', 'b', 'c'], 100, 10)
    assert report['distinct_tasks_attempted'] == 2
    assert report['distinct_tasks_verified'] == 1
    assert report['selected_query_records'] == 2
    assert report['attempts_finished_after_nominal_budget'] == 1
    assert report['stages']['pseudocode_prepass']['reported_tokens'] == 60
    assert report['by_task']['c']['attempts'] == 0


def fixture():
    return {'label': 'base', 'panel_sha256': 'panel', 'solutions_sha256': 'labels',
            'model_config_sha256': 'model', 'adapter_sha256': 'adapter',
            'server': {'image_id': 'digest', 'command': ['--max-model-len', '262144']},
            'settings': {key: value for key, value in zip(
                ('decoding_mode', 'concurrency', 'airv_mode', 'policy',
                 'startup_inclusive_budget_seconds', 'sampling_seed_offset',
                 'persistent_vllm_compile_cache', 'query_outputs_available_to_model'),
                ('two-stage', 30, 'outer', 'no-repair', 600, 0, False, False))},
            'elapsed_seconds': 630, 'top1_points': 1, 'top2_points': 1,
            'task_scores': {'a': {'top1_points': 1, 'top2_points': 1},
                            'b': {'top1_points': 0, 'top2_points': 0}},
            'attempt_summary': {'by_task': {'a': {'attempts': 1}, 'b': {'attempts': 2}}}}


def test_serving_and_seed_confounds_fail_closed():
    base = fixture()
    other = copy.deepcopy(base)
    other['server']['command'][-1] = '65536'
    with pytest.raises(ValueError, match='unmatched server'):
        compare(base, [other])
    other = copy.deepcopy(base)
    other['settings']['sampling_seed_offset'] = 1
    with pytest.raises(ValueError, match='sampling_seed_offset'):
        compare(base, [other])


def test_one_extra_solve_is_diagnostic_not_automatic_promotion():
    base = fixture()
    other = copy.deepcopy(base)
    other['label'] = 'adapter'
    other['task_scores']['b']['top2_points'] = 1
    other['top2_points'] = 2
    report = compare(base, [other])
    assert report['comparisons'][0]['top2_delta'] == 1
    assert report['comparisons'][0]['paired_tasks'][1]['top2_delta'] == 1
    assert report['automatic_promotion_authorized'] is False


def test_loading_rejects_unfrozen_or_changed_evidence(tmp_path):
    archive = tmp_path / 'archive'
    root = archive / 'adapter-r0'
    (root / 'pilot').mkdir(parents=True)
    result_path = tmp_path / 'RESULT.json'
    paths = [root / name for name in ('GENERATION_FROZEN', 'ALL_ARMS_FROZEN',
             'EXECUTION_SETTINGS.json', 'MODEL_CONFIG_SHA256SUM', 'ADAPTER_SHA256SUMS',
             'TRAINING_COMPLETE.json', 'pilot/records.json', 'pilot/submission.json')]
    for path in paths:
        path.write_text('{}')
    (root / 'GLOBAL_STARTED_UNIX').write_text('100')
    (root / 'EXECUTION_SETTINGS.json').write_text(json.dumps(fixture()['settings']))
    (root / 'container_inspect.json').write_text(json.dumps([
        {'Config': {'Cmd': ['serve']}, 'HostConfig': {}, 'Image': 'digest'}]))
    result = {'status': 'frozen_scored', 'scored_host_side_after_all_arms_frozen': True,
              'evaluation_query_answers_used': False, 'original_evaluation_queries_present': False,
              'panel_manifest_sha256': 'panel', 'solutions_sha256': 'labels',
              'arms': [{'name': 'adapter-r0', 'elapsed_seconds': 630,
                        'official_equivalent_top1_points': 0, 'official_equivalent_top2_points': 0,
                        'tasks': [{'task_id': 'a', 'top1_points': 0, 'top2_points': 0}],
                        'sha256': {path.name: sha(path) for path in paths}}]}
    result_path.write_text(json.dumps(result))
    (archive / 'RESULT.json').write_bytes(result_path.read_bytes())
    with pytest.raises(ValueError, match='archive is not frozen'):
        load_arm('adapter', result_path, archive)
    (archive / 'ALL_ARMS_FROZEN').write_text('frozen')
    assert load_arm('adapter', result_path, archive)['attempt_summary']['attempts'] == 0
    (root / 'pilot/records.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='frozen evidence hash mismatch: records.json'):
        load_arm('adapter', result_path, archive)
