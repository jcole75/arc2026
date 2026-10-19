import importlib
from pathlib import Path

import pytest


@pytest.fixture
def extended(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    return importlib.import_module('run_arc2_fresh_rl_extended_20260924')


def review_fixture(e):
    plan = {'accepted_update_count': 8}
    review = {
        'status': 'PASS_COMPLETE_MATCHED_PAIR',
        'accepted_candidate_updates': 8,
        'adapter_sha256': e.ADAPTER8_SHA,
        'optimizer_sha256': e.OPTIMIZER8_SHA,
        'generation_requests_issued_by_review': 0,
        'optimizer_operations_by_review': 0,
        'next_optimizer_update_permitted': False,
        'zero_additional_optimizer_files': True,
        'selected_policy': 'base',
        'service': {'ActiveState': 'inactive', 'ExecMainStatus': '0'},
    }
    result = {
        'status': 'complete',
        'plan': plan,
        'arms': {
            'base': {'score': {'correct_top1': 12}},
            'trained': {'score': {'correct_top1': 8}},
        },
    }
    dispatch = {'candidate_identity': {
        'adapter_sha256': e.ADAPTER8_SHA,
        'optimizer_sha256': e.OPTIMIZER8_SHA,
    }}
    terminal = {'finished_unix': 123.0}
    return review, result, plan, dispatch, terminal


def admitted_parent_fixture(e, tmp_path, monkeypatch):
    parent = tmp_path/'r71'
    root = parent/'work/acceptance'
    (parent/'bundle').mkdir(parents=True)
    root.mkdir(parents=True)
    adapter = root/'update_008/policy_adapter'
    optimizer = root/'update_008/optimizer.pt'
    adapter.mkdir(parents=True)
    (adapter/'adapter_model.safetensors').write_bytes(b'accepted-adapter')
    optimizer.write_bytes(b'accepted-optimizer')
    pending = root/'group_016/GROUP.json'
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text('{"identity":{"task_id":"t16"}}')
    identity = {
        'adapter': str(adapter), 'adapter_sha256': e.ADAPTER8_SHA,
        'optimizer': str(optimizer), 'optimizer_sha256': e.OPTIMIZER8_SHA,
        'completed_updates': 8, 'parent_result_sha256': 'r71-result',
        'next_policy_group_sha256': e.GROUP16_SHA,
    }
    policy = {'training_boards': 'external', 'second_answer_phase': False}
    template = {'system_prompt_sha256': 'system', 'tool_schema_sha256': 'tools'}
    curriculum = {'seed': 2026092401, 'task_order': [f't{i}' for i in range(17)]}
    root.joinpath('CURRICULUM.json').write_text(__import__('json').dumps(curriculum))
    root.joinpath('PLAN.json').write_text(__import__('json').dumps(
        {'evaluation_cadence': {'next_full_comparison_after_cumulative_updates': 8}}))
    root.joinpath('RESULT.json').write_text(__import__('json').dumps(
        {'adapter_sha256': e.ADAPTER8_SHA, 'optimizer_sha256': e.OPTIMIZER8_SHA}))
    review, result, plan, dispatch, terminal = review_fixture(e)
    plan['candidate_identity'] = identity
    dispatch['candidate_identity'] = identity
    result['plan'] = plan
    r72 = tmp_path/'r72'
    bundle = r72/'bundle'; bundle.mkdir(parents=True)
    for path, value in {
        'review.json': review, 'result.json': result, 'plan.json': plan,
        'dispatch.json': dispatch, 'terminal.json': terminal,
    }.items():
        (r72/path).write_text(__import__('json').dumps(value))
    monkeypatch.setattr(e, 'PARENT', parent)
    monkeypatch.setattr(e, 'R72', r72)
    monkeypatch.setattr(e, 'R72_REVIEW', r72/'review.json')
    monkeypatch.setattr(e, 'R72_RESULT', r72/'result.json')
    monkeypatch.setattr(e, 'R72_PLAN', r72/'plan.json')
    monkeypatch.setattr(e, 'R72_DISPATCH', r72/'dispatch.json')
    monkeypatch.setattr(e, 'R72_TERMINAL', r72/'terminal.json')
    monkeypatch.setattr(e, 'R72_BUNDLE', bundle)
    monkeypatch.setattr(e, 'verify_manifest', lambda *args: None)
    monkeypatch.setattr(e, '_require_hash', lambda *args: args[0])
    monkeypatch.setattr(e.evaluation, 'admit_parent', lambda tasks: (identity, policy, template))
    monkeypatch.setattr(e.evaluation, 'candidate_unchanged', lambda value: None)
    monkeypatch.setattr(e, 'r72_service_state', lambda: {'ActiveState': 'inactive', 'ExecMainStatus': '0', 'MainPID': '0'})
    monkeypatch.setattr(e, 'digest', lambda path: e.GROUP16_SHA if Path(path).resolve() == pending.resolve() else 'unused')
    return identity, plan, dispatch, pending


def test_admission_binds_r72_identity_and_inherited_group(extended, tmp_path, monkeypatch):
    identity, plan, dispatch, pending = admitted_parent_fixture(extended, tmp_path, monkeypatch)
    parent = extended.admit_parent({})
    assert parent['index'] == 16
    assert parent['adapter'] == Path(identity['adapter'])
    assert parent['optimizer'] == Path(identity['optimizer'])
    assert parent['pending'] == pending
    assert parent['extended_contract'] == extended.EXTENDED_CONTRACT


@pytest.mark.parametrize('mutation', ['candidate', 'group', 'service'])
def test_admission_rejects_changed_r72_or_inherited_state(extended, tmp_path, monkeypatch, mutation):
    identity, plan, dispatch, pending = admitted_parent_fixture(extended, tmp_path, monkeypatch)
    if mutation == 'candidate':
        plan['candidate_identity'] = {**identity, 'optimizer_sha256': 'changed'}
        extended.R72_PLAN.write_text(__import__('json').dumps(plan))
    elif mutation == 'group':
        monkeypatch.setattr(extended, 'digest', lambda path: 'changed' if Path(path).resolve() == pending.resolve() else 'unused')
    else:
        monkeypatch.setattr(extended, 'r72_service_state', lambda: {'ActiveState': 'active', 'ExecMainStatus': '0', 'MainPID': '123'})
    with pytest.raises(ValueError):
        extended.admit_parent({})


def test_contract_records_future_64_authorization_without_dispatching_it(extended):
    assert extended.EXTENDED_CONTRACT['target_cumulative_updates'] == 32
    assert extended.EXTENDED_CONTRACT['overall_authorized_ceiling'] == 64
    assert extended.EXTENDED_CONTRACT['no_intermediate_matched_holdout'] is True
    assert extended.EXTENDED_CONTRACT['supersedes_historical_r72_optimizer_stop'] is True


def test_r72_review_accepts_historical_stop_only_under_new_contract(extended):
    review, result, plan, dispatch, terminal = review_fixture(extended)
    assert extended.validate_evaluation_review(review, result, plan, dispatch, terminal) is None
    review['next_optimizer_update_permitted'] = True
    with pytest.raises(ValueError):
        extended.validate_evaluation_review(review, result, plan, dispatch, terminal)


@pytest.mark.parametrize('field,value', [
    ('adapter_sha256', 'changed'),
    ('optimizer_sha256', 'changed'),
    ('accepted_candidate_updates', 9),
    ('status', 'FAILED'),
])
def test_r72_review_rejects_changed_candidate_or_count(extended, field, value):
    review, result, plan, dispatch, terminal = review_fixture(extended)
    review[field] = value
    with pytest.raises(ValueError):
        extended.validate_evaluation_review(review, result, plan, dispatch, terminal)


def update_fixture(e, *, prior=8, target=32, optimizer_preserved=True):
    result = {
        'status': 'PASS', 'native_rl_update': True, 'optimizer_updates': prior + 1,
        'optimizer_state_preserved': optimizer_preserved, 'group_sha256': 'group',
        'full_gradient_coverage': True, 'adapter_sha256': 'new',
        'changed_adapter_tensors': 992, 'gradient_norm': .1, 'loss': -.1,
        'backend_audit': {
            'usable_with_correction': True,
            'gradient_selection': {'selected_fraction': 1, 'skipped_requests': 0},
        },
    }
    preflight = {'max_sequence_tokens': 65536, 'dropped_tokens': 0}
    return result, preflight


def test_extended_update_preserves_optimizer_lineage(extended):
    result, preflight = update_fixture(extended)
    # The shared gate is used by the delegated controller and still accepts
    # the first new step only when the saved optimizer state is continuous.
    extended.pilot.require_continued_update(result, preflight, prior_updates=8,
        original_sha='old', group_sha='group', maximum_updates=32)
    result['optimizer_state_preserved'] = False
    with pytest.raises(ValueError):
        extended.pilot.require_continued_update(result, preflight, prior_updates=8,
            original_sha='old', group_sha='group', maximum_updates=32)


@pytest.mark.parametrize('prior,target', [(32, 32), (33, 32), (63, 32)])
def test_shared_gate_rejects_update_count_beyond_segment(extended, prior, target):
    result, preflight = update_fixture(extended, prior=prior, target=target)
    with pytest.raises(ValueError):
        extended.pilot.require_continued_update(result, preflight, prior_updates=prior,
            original_sha='old', group_sha='group', maximum_updates=target)


def test_entry_uses_frozen_r71_parent_and_new_contract(extended, monkeypatch):
    calls = []
    monkeypatch.setattr(extended.pilot, 'main', lambda **kwargs: calls.append(kwargs))
    extended.main()
    assert calls == [{
        'parent_admitter': extended.admit_parent,
        'initial_updates': 8,
        'target_updates': 32,
        'parent_path': extended.PARENT,
        'parent_sha': extended.PARENT_SHA,
        'parent_waiter': extended.wait_parent,
        'extended_contract': extended.EXTENDED_CONTRACT,
    }]


def test_frozen_parent_and_review_are_distinct_from_new_output(extended):
    assert 'r71' in str(extended.PARENT)
    assert 'r72' in str(extended.R72)
    assert extended.PARENT != extended.R72
