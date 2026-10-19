import copy
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('prepare_rlvr_evalonly_panel'), importlib.import_module('rlvr_core')


def task(n):
    return {'train': [{'input': [[n % 10]], 'output': [[(n + 1) % 10]]}],
            'test': [{'input': [[n % 10] for _ in range(n + 1)]}]}


def test_selection_uses_existing_holdout_without_extra_reservation(modules):
    build, _ = modules
    tasks = {str(n): task(n) for n in range(35)}
    old = {'heldout_ids': [str(n) for n in range(30)]}
    selected, receipt = build.select_panel(tasks, tasks, old, {'task_ids': ['34']})
    assert set(selected) == set(old['heldout_ids'])
    assert receipt['additional_reserved_tasks'] == 0
    with_labels = copy.deepcopy(tasks)
    for t in with_labels.values():
        t['test'][0]['output'] = [[9]]
    assert build.select_panel(with_labels, with_labels, old, {'task_ids': ['34']})[0] == selected
    with pytest.raises(ValueError, match='RL exposure'):
        build.select_panel(tasks, tasks, old, {'task_ids': ['0']})
    tasks['duplicate'] = copy.deepcopy(tasks['0'])
    with pytest.raises(ValueError, match='visible duplicate'):
        build.select_panel(tasks, tasks, old, {'task_ids': ['duplicate']})


@pytest.fixture
def panel_dataset(tmp_path, modules):
    build, _ = modules
    (tmp_path/'actor').mkdir(); (tmp_path/'grader').mkdir()
    panel={'a': task(1), 'b': task(2)}
    panel['b']['test'].append({'input': [[4]]})
    files={'actor/development_challenges.json': panel,
           'grader/development_solutions.json': {'a': [[[3]]], 'b': [[[4]], [[5]]]},
           'RL_EXPOSURE_AUDIT.json': {'task_ids': ['used']}}
    for name, value in files.items():
        (tmp_path/name).write_text(json.dumps(value))
    manifest={'splits': {'development': {'task_ids': ['a','b'], 'task_count': 2, 'query_count': 3},
                          'train': {'task_ids': ['used']}}, 'heldout_ids': ['held'],
              'artifact_sha256': {name: build.sha(tmp_path/name) for name in files},
              'evaluation_only_development': True, 'exposed_rl_task_ids': ['used'],
              'source_by_task': {'a': 'official_evaluation', 'b': 'official_evaluation'}}
    (tmp_path/'MANIFEST.json').write_text(json.dumps(manifest))
    return tmp_path, manifest


def test_frozen_panel_uses_manifest_output_count(modules, panel_dataset):
    _, core = modules
    directory, _ = panel_dataset
    _, panel, gold = core.validate_development(directory)
    assert sum(len(t['test']) for t in panel.values()) == 3
    assert len(gold['b']) == 2


@pytest.mark.parametrize('mutation,match', [
    ('training_source', 'evaluation tasks only'), ('overlap', 'overlaps'),
    ('exposure', 'recorded RL exposure'), ('labels', 'actor sees query labels'),
])
def test_invalid_development_fails_before_gpu_work(modules, panel_dataset, mutation, match):
    build, core = modules
    directory, manifest = panel_dataset
    if mutation=='training_source': manifest['source_by_task']['a']='official_training'
    if mutation=='overlap': manifest['heldout_ids'].append('a')
    if mutation=='exposure':
        manifest['exposed_rl_task_ids'].append('a')
        p=directory/'RL_EXPOSURE_AUDIT.json';p.write_text(json.dumps({'task_ids': ['used','a']}))
        manifest['artifact_sha256']['RL_EXPOSURE_AUDIT.json']=build.sha(p)
    if mutation=='labels':
        p=directory/'actor/development_challenges.json'; d=json.loads(p.read_text())
        d['a']['test'][0]['output']=[[3]];p.write_text(json.dumps(d))
        manifest['artifact_sha256']['actor/development_challenges.json']=build.sha(p)
    (directory/'MANIFEST.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=match): core.validate_development(directory)
