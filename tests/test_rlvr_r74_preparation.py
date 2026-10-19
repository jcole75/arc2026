import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def r74(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_r74_20260925')


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def parent_fixture(r74, tmp_path, monkeypatch):
    parent = tmp_path / 'r73'
    root = parent / 'work/acceptance'
    monkeypatch.setattr(r74, 'PARENT', parent)
    monkeypatch.setattr(r74, 'ROOT', root)
    monkeypatch.setattr(r74, 'verify_manifest', lambda *args: None)
    monkeypatch.setattr(r74, '_hash', lambda *args: None)
    monkeypatch.setattr(r74, 'service_state', lambda: {
        'MainPID': '0', 'Result': 'exit-code',
        'ExecMainStatus': '1', 'ActiveState': 'failed',
    })
    curriculum = {'seed': 2026092401, 'task_order': [f't{i}' for i in range(1089)]}
    curriculum['task_order'][30] = 'e87109e9'
    curriculum['task_order'][31] = '3a301edc'
    _write(root / 'CURRICULUM.json', curriculum)
    _write(root / 'PLAN.json', {
        'target_updates': 32, 'initial_updates': 8,
        'dataset_manifest_sha256': r74.DATA_SHA,
        'selection': {'training_boards': 'external'},
        'evaluation_cadence': {'next_full_comparison_after_cumulative_updates': 32},
        'assessed_evaluation': {'status': 'ASSESSED'},
    })
    _write(root / 'STATUS.json', {
        'phase': 'failed', 'completed_updates': 13,
        'error': "RuntimeError('bounded groups produced no quality contrast; no further update')",
    })
    _write(root / 'UPDATES.json', [{'optimizer_updates': i} for i in range(9, 14)])
    _write(root / 'update_013/RESULT.json', {
        'status': 'PASS', 'optimizer_updates': 13,
        'adapter_sha256': r74.ADAPTER13_SHA,
        'optimizer_sha256': r74.OPTIMIZER13_SHA,
    })
    _write(root / 'PRESENTATION_REFERENCE.json', {'presentation': 'bound'})
    for i in (27, 28, 29, 30):
        _write(root / f'group_{i:03d}/GROUP.json', {'group_index': i})
    _write(parent / r74.STOP_REVIEW, {
        'status': 'PASS_R73_BOUNDED_NO_SIGNAL_STOP_VERIFIED',
        'accepted_updates': 13,
        'all_four_candidate_task_ids': [
            'b7cb93ac', 'a395ee82', '846bdb03', 'e87109e9',
        ],
        'updates_sha256': r74.UPDATES_SHA,
        'status_sha256': r74.STATUS_SHA,
        'group_diagnostics_sha256': r74.DIAGNOSTICS_SHA,
        'group30_sha256': r74.GROUP30_SHA,
        'all_four_candidate_group_sha256': [
            r74.digest(root / f'group_{i:03d}/GROUP.json') for i in (27, 28, 29, 30)
        ],
    })
    _write(parent / r74.SAVED13_REVIEW, {
        'status': 'PASS_UPDATE13_SAVED_OPTIMIZER_CPU_ONLY',
        'optimizer_parameter_count': 992,
        'saved_optimizer_steps': 13,
        'fully_accepted_updates': 12,
        'adapter_sha256': r74.ADAPTER13_SHA,
        'optimizer_sha256': r74.OPTIMIZER13_SHA,
        'evidence_sha256': {},
    })
    _write(root / 'GROUP_DIAGNOSTICS.json', [
        {'disposition': 'skip_low_dense_reward_contrast',
         'reward_range': 0, 'selected_tokens': 0}
        for _ in range(4)
    ])
    return root, {str(i): {} for i in range(1090)}


def test_admission_starts_fresh_group31_from_exact_accepted13(r74, tmp_path, monkeypatch):
    root, tasks = parent_fixture(r74, tmp_path, monkeypatch)
    parent = r74.admit_parent(tasks)
    assert parent['adapter'] == root / 'update_013/policy_adapter'
    assert parent['optimizer'] == root / 'update_013/optimizer.pt'
    assert parent['pending'] is None
    assert parent['index'] == 31
    assert parent['bounded_no_signal_stop'] is True
    assert parent['extended_contract'] == r74.CONTRACT
    assert r74.CONTRACT['max_groups_per_update'] == 4
    assert r74.CONTRACT['target_cumulative_updates'] == 32


@pytest.mark.parametrize('mutation', ['service', 'status', 'ledger', 'group', 'update14'])
def test_admission_rejects_changed_parent_or_replay(r74, tmp_path, monkeypatch, mutation):
    root, tasks = parent_fixture(r74, tmp_path, monkeypatch)
    if mutation == 'service':
        monkeypatch.setattr(r74, 'service_state', lambda: {'ActiveState': 'active'})
    elif mutation == 'status':
        _write(root / 'STATUS.json', {'phase': 'failed', 'completed_updates': 13,
                                    'error': 'numerical gate failed'})
    elif mutation == 'ledger':
        _write(root / 'UPDATES.json', [{'optimizer_updates': i} for i in (9, 10, 11, 13)])
    elif mutation == 'group':
        _write(root / 'GROUP_DIAGNOSTICS.json', [
            {'disposition': 'skip_low_dense_reward_contrast',
             'reward_range': 0.2, 'selected_tokens': 0}
            for _ in range(4)
        ])
    else:
        (root / 'update_014').mkdir()
    with pytest.raises(ValueError):
        r74.admit_parent(tasks)


def test_entry_is_separate_and_requires_new_contract(r74, monkeypatch):
    calls = []
    monkeypatch.setattr(r74.segment, 'main', lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr('sys.argv', ['run_arc2_fresh_rl_r74_20260925.py'])
    r74.main()
    assert len(calls) == 1
    args = calls[0]
    assert args['parent_admitter'] is r74.admit_parent
    assert args['fresh_initial_group'] is True
    assert args['initial_updates'] == 13
    assert args['target_updates'] == 32
    assert args['extended_contract'] is r74.CONTRACT


def test_new_segment_stops_after_four_fresh_zero_signal_groups(r74, tmp_path, monkeypatch):
    """The new entry starts at31 and does not turn a bounded stop into replay."""
    from types import SimpleNamespace
    import sys

    segment = r74.segment
    bundle = tmp_path / 'bundle'
    (bundle / 'harness').mkdir(parents=True)
    (bundle / 'SHA256SUMS').write_text('draft test')
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'MANIFEST.json').write_text('{}')
    setup = tmp_path / 'setup'
    setup.mkdir()
    adapter = tmp_path / 'parent/policy_adapter'
    adapter.mkdir(parents=True)
    (adapter / 'adapter_model.safetensors').write_bytes(b'accepted13')
    optimizer = tmp_path / 'parent/optimizer.pt'
    optimizer.write_bytes(b'optimizer13')
    order = [f't{i}' for i in range(1089)]
    curriculum = {'seed': 5, 'task_order': order,
                  'rows': [{'task_id': t} for t in order]}
    policy = {'system_date': '2026-09-24'}
    parent = {'adapter': adapter, 'optimizer': optimizer, 'pending': None,
              'index': 31, 'policy': policy, 'template': {},
              'curriculum': curriculum, 'seed': 5,
              'parent_result_sha256': 'accepted13-result',
              'bounded_no_signal_stop': True,
              'assessed_evaluation': {'status': 'ASSESSED'},
              'evaluation_cadence': {'next_full_comparison_after_cumulative_updates': 32},
              'extended_contract': r74.CONTRACT}
    events = []
    monkeypatch.setattr(segment, 'DATA', data)
    monkeypatch.setattr(segment, 'DATA_SHA', segment.digest(data / 'MANIFEST.json'))
    monkeypatch.setattr(segment, 'SETUP', setup)
    monkeypatch.setattr(segment, 'verify_manifest', lambda *args: None)
    monkeypatch.setattr(segment.fresh, 'validate_evaluation_source', lambda *args: None)
    monkeypatch.setattr(segment, 'validate_data', lambda: {t: {} for t in order})
    monkeypatch.setattr(segment, 'group_diagnostics',
                        lambda group, metadata, disposition, result=None:
                        {'task_id': group['identity']['task_id'],
                         'disposition': disposition})
    monkeypatch.setattr(segment, 'summarize_groups', lambda rows: {})
    monkeypatch.setattr(segment, 'require_group', lambda *args, **kwargs: None)
    monkeypatch.setattr(segment, 'has_learning_signal', lambda episodes: False)
    evaluation = importlib.import_module('run_arc2_fresh_rl_eight_update_evaluation_20260924')
    monkeypatch.setattr(evaluation, 'require_export', lambda *args: None)
    monkeypatch.setattr(segment.fresh, 'gpu_processes', lambda: [])
    monkeypatch.setattr(segment.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(segment.fresh, 'spawn',
                        lambda *args: pytest.fail('zero-signal groups cannot launch optimizer'))

    def serve(folder, *_args, **_kwargs):
        receipt = folder / 'serving.json'
        segment.write_json(receipt, {
            'adapter_effect': {'activation_demonstrated': True}})
        events.append(('serve', None))
        return SimpleNamespace(receipt_path=receipt,
                               stop_server=lambda: events.append(('stop', None)))

    def canary(folder, *_args):
        folder.mkdir()
        segment.write_json(folder / 'ACCEPTANCE.json', {'status': 'PASS'})
        events.append(('native', None))
        return {'policy_adapter_sha256': segment.digest(adapter / 'adapter_model.safetensors')}

    def collect(folder, tid, _task, _adapter, _source, _policy, _template, _seed, seconds):
        assert seconds == 600
        events.append(('group', tid))
        folder.mkdir()
        group = {'identity': {'task_id': tid}, 'episodes': [
            {'reward': 0.0, 'valid': True} for _ in range(4)]}
        segment.write_json(folder / 'GROUP.json', group)
        return group

    monkeypatch.setattr(segment, 'start_pinned_server', serve)
    monkeypatch.setattr(segment.fresh, 'native_gate', canary)
    monkeypatch.setattr(segment.fresh, 'collect_group', collect)
    output = tmp_path / 'run/work/acceptance'
    monkeypatch.setattr(sys, 'argv', ['r74', '--bundle', str(bundle),
                                     '--output', str(output)])
    with pytest.raises(RuntimeError, match='bounded groups produced no quality contrast'):
        segment.main(parent_admitter=lambda _tasks: parent,
                     parent_waiter=lambda _work: None, parent_path=tmp_path / 'parent',
                     parent_sha='parent', initial_updates=13, target_updates=32,
                     fresh_initial_group=True, extended_contract=r74.CONTRACT)
    assert [tid for kind, tid in events if kind == 'group'] == order[31:35]
    assert not (output / 'update_014').exists()
    assert not (output / 'group_035').exists()
    assert json.loads((output / 'STATUS.json').read_text())['completed_updates'] == 13
