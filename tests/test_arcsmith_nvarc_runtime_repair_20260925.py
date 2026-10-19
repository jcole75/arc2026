"""CPU regression probes for the actual submitted and repaired notebook code."""
from __future__ import annotations

import ast
import bz2
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import repair_arcsmith_nvarc_runtime_20260925 as repair
import verify_readable_opencode_l4_notebook_20260922 as verifier
import test_nvarc_primary_fill_audit_20260922 as harness

AUDIT = ROOT / 'work/arcsmith_score625_audit_20260925'
pytestmark = pytest.mark.skipif(
    not (AUDIT / 'nvarc-arcsmith-l4x4/source.ipynb').is_file()
    or not (AUDIT / 'nvarc93k-5e5-primary-2e5-unattempted-fill-20260921/source.ipynb').is_file(),
    reason='These regression probes require the saved, version-verified Kaggle source snapshots.',
)


@pytest.fixture(scope='module')
def notebooks():
    old = json.loads((AUDIT / 'nvarc-arcsmith-l4x4/source.ipynb').read_text())
    reference = json.loads((AUDIT / 'nvarc93k-5e5-primary-2e5-unattempted-fill-20260921/source.ipynb').read_text())
    return old, repair.repair(old, reference)


def test_repair_keeps_arcsmith_bundle_admission_and_clock(notebooks):
    old, fixed = notebooks
    before, after = map(repair.writefiles, notebooks)
    assert {k: v for k, v in before.items() if '/bundle/' in k} == {
        k: v for k, v in after.items() if '/bundle/' in k}
    assert repair.source(old['cells'][-1]) == repair.source(fixed['cells'][-1])
    assert '--slot-report' in repair.source(fixed['cells'][-1])
    for name in ('compute_end_time', 'challenges_path', 'is_rerun'):
        assert repair.function(before['settings.py'], name) == repair.function(after['settings.py'], name)
    assert all('_CompileConfigStub' not in repair.source(c) for c in fixed['cells'])
    assert '4.55.4' in after['arc_solver.py']
    assert len(verifier._verify_kaggle_nvarc_writefile([
        repair.source(c) for c in fixed['cells'] if c['cell_type'] == 'code'])) == 8


def test_repaired_primary_remains_one_phase_with_no_extra_lr(notebooks, tmp_path, monkeypatch):
    modules = repair.writefiles(notebooks[1])
    calls = []
    class Queue:
        def __init__(self): self.items = []
        def put(self, x): self.items.append(x)
    config = SimpleNamespace(apply_runtime_environment=lambda: None, OUTPUT_DIR=str(tmp_path),
                             TTT_GROUP_SIZE=1, INFERENCE_GROUP_SIZE=1, NUM_GPUS=4,
                             augmentation_summary=lambda: '')
    ns = harness.load(modules['starter.py'], {'main', 'chunked'}, CFG=config,
        mp=SimpleNamespace(Manager=lambda: SimpleNamespace(Queue=Queue),
                           spawn=lambda target, args, **kwargs: calls.append(args)),
        keys_to_run=lambda: ['a', 'b'], clear_worker_flags=lambda _: None, local_worker=object())
    ns['main'](10000)
    assert len(calls) == 1
    queue, deadline = calls[0]
    assert queue.items == [('a',), ('b',), None, None, None, None]
    assert deadline == 10000
    args = harness.load(modules['arc_solver.py'], {'make_train_args'})['make_train_args']()
    assert args['learning_rate'] == 5e-5
    assert args['save_strategy'] == 'no'
    assert args['logging_nan_inf_filter'] is False


def test_hidden_task_selection_uses_all_ids_and_visible_size_only(notebooks, tmp_path):
    modules = repair.writefiles(notebooks[1])
    tasks = {'z-small': {'train': [], 'test': [{'input': [[1]]}]},
             'a-large': {'train': [{'input': [[1]*10], 'output': [[2]*10]}],
                         'test': [{'input': [[1]*10]}]}}
    path = tmp_path / 'hidden.json'
    path.write_text(json.dumps(tasks))
    cfg = SimpleNamespace(challenges_path=lambda: str(path), is_rerun=lambda: True,
                          EVAL_ONLY_KEYS=['nonexistent-public-canary'])
    ns = harness.load(modules['starter.py'], {'keys_to_run', 'visible_task_cells'}, CFG=cfg)
    assert ns['keys_to_run']() == ['z-small', 'a-large']


@pytest.mark.parametrize('bad', [None, 'nan_probe', 'nan_training', 'no_labels', 'no_steps'])
def test_training_health_rejects_invalid_training(notebooks, tmp_path, bad):
    modules = repair.writefiles(notebooks[1])
    ns = harness.load(modules['arc_solver.py'], {'record_training_health'},
                      CFG=SimpleNamespace(TRAINING_HEALTH_DIR=str(tmp_path)))
    probe = {'supervised_tokens': 12, 'loss': 0.01}
    stats = SimpleNamespace(training_loss=0.005, global_step=32)
    if bad == 'nan_probe': probe['loss'] = float('nan')
    if bad == 'nan_training': stats.training_loss = float('nan')
    if bad == 'no_labels': probe['supervised_tokens'] = 0
    if bad == 'no_steps': stats.global_step = 0
    if bad:
        with pytest.raises(RuntimeError, match='training health failed'):
            ns['record_training_health'](['a'], probe, stats)
    else:
        assert ns['record_training_health'](['a'], probe, stats)['passed']
    assert json.loads((tmp_path / 'a.json').read_text())['passed'] == (bad is None)


def test_actual_task_deadline_and_candidate_preservation(notebooks, tmp_path, monkeypatch):
    old, fixed = map(repair.writefiles, notebooks)
    original_load = harness.load
    def bind_training_fake(*args, **kwargs):
        # Training is mocked by the existing harness. Test its health check
        # independently above; exercise real decode/rescore/publish code here.
        return original_load(*args, record_training_health=lambda *_: None, **kwargs)
    monkeypatch.setattr(harness, 'load', bind_training_fake)
    before, after = tmp_path / 'before', tmp_path / 'after'
    before.mkdir(); after.mkdir()
    with pytest.raises(RuntimeError, match='injected rescore OOM'):
        harness.run_group(old['arc_solver.py'], before)
    assert not (before / 'task_0.identity').exists()
    deadlines = harness.run_group(fixed['arc_solver.py'], after)
    with bz2.open(after / 'task_0.identity', 'rb') as stream:
        rows = pickle.load(stream)
    assert [r['solution'].tolist() for r in rows] == [[[7]], [[8]]]
    assert deadlines and all(value == 1420 for _, value in deadlines)


def test_fallback_cache_correct_and_square_future_leak_removed(notebooks):
    import torch
    torch.set_num_threads(1)
    old, fixed = map(repair.writefiles, notebooks)
    old_function = next(n for n in ast.walk(ast.parse(old['starter.py']))
                        if isinstance(n, ast.FunctionDef) and n.name == '_fallback_flash_attn_func')
    scope = {'torch': torch, '_F': torch.nn.functional}
    exec(compile(ast.Module(body=[old_function], type_ignores=[]), 'submitted-helper', 'exec'), scope)
    previous = scope['_fallback_flash_attn_func']
    repaired = harness.load(fixed['arc_solver.py'], {'_fallback_flash_attn_func'},
                            torch=torch, _F=torch.nn.functional)['_fallback_flash_attn_func']
    q = k = torch.ones(1, 4, 1, 2)
    v = torch.tensor([0., 2., 4., 6.]).reshape(1, 4, 1, 1).expand_as(k).clone()
    old_before, new_before = previous(q, k, v), repaired(q, k, v)
    v[:, -1] = 1000
    assert not torch.equal(old_before[:, :-1], previous(q, k, v)[:, :-1])
    assert torch.equal(new_before[:, :-1], repaired(q, k, v)[:, :-1])
    # Do not misdiagnose the previously fixed cached one-query path.
    q = q[:, :1]
    assert torch.equal(previous(q, k, v, causal=True), repaired(q, k, v, causal=True))
