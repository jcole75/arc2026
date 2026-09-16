"""Host-only verification and baseline-preserving merge for passive candidates.

This module is a worker building block, not a live dispatcher. Verification
receives an immutable source and a label-safe task; the solver sandbox sees only
one input per execution. No result is sent to the model. Callers must publish
accepted grids atomically and check publication time against the same deadline.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from collections.abc import Callable
from typing import Any

try:
    from .opencode_early_snapshot_queue import sanitize_task
except ImportError:
    from opencode_early_snapshot_queue import sanitize_task


def projected_task_sha256(task: dict) -> str:
    """Bind a receipt to exactly the train pairs and query inputs it checked."""
    projected = sanitize_task(task)
    return hashlib.sha256(json.dumps(
        projected, sort_keys=True, separators=(',', ':'),
    ).encode()).hexdigest()


def verify_candidate(source: bytes, *, source_sha256: str, task: dict,
                     scratch_parent: Path, cutoff_unix: float, config: Any,
                     clock: Callable[[], float] = time.time,
                     execute: Callable | None = None) -> dict:
    if execute is None:
        try:
            from .opencode_early_answer_worker import _execute_query
        except ImportError:
            from opencode_early_answer_worker import _execute_query
        execute = _execute_query
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != source_sha256:
        raise ValueError('immutable source hash mismatch')
    if not math.isfinite(cutoff_unix):
        raise ValueError('worker requires a finite run cutoff')
    projected = sanitize_task(task)  # Rejects query labels and unsupported fields.
    task_sha256 = projected_task_sha256(projected)
    started = clock()
    receipt = {'source_sha256':source_sha256,'task_sha256':task_sha256,'started_unix':started,
               'cutoff_unix':cutoff_unix,'training':[],'query_execution':[],
               'training_ok':False,'candidates':None,'status':'pending',
               'model_feedback':False,'query_answers_loaded':False}
    def finish(status):
        receipt['finished_unix']=clock()
        receipt['seconds']=receipt['finished_unix']-started
        receipt['status']=status
        if receipt['finished_unix']>cutoff_unix:
            receipt['status']='run_cutoff'
            receipt['candidates']=None
        return receipt
    with tempfile.TemporaryDirectory(prefix='passive-candidate-',dir=scratch_parent) as temporary:
        def run_input(grid,index):
            remaining=cutoff_unix-clock()
            if remaining<=0:return None
            bounded=replace(config,timeout_seconds=min(config.timeout_seconds,remaining))
            return execute(source,{'test_index':index,'input':grid},Path(temporary),bounded)
        for index,pair in enumerate(projected['train']):
            result=run_input(pair['input'],index)
            if result is None:return finish('run_cutoff')
            exact=result.get('status')=='ok' and result.get('grid')==pair['output']
            receipt['training'].append({'pair_index':index,'status':result.get('status'),
                                        'exact':exact,'error':result.get('error')})
            if not exact:
                return finish('training_mismatch' if result.get('status')=='ok'
                              else 'training_'+str(result.get('status') or 'unavailable'))
        receipt['training_ok']=True
        values=[]
        for index,item in enumerate(projected['test']):
            result=run_input(item['input'],index)
            if result is None:return finish('run_cutoff')
            values.append(result.get('grid') if result.get('status')=='ok' else None)
            receipt['query_execution'].append({'test_index':index,'status':result.get('status'),
                                               'error':result.get('error')})
        receipt['candidates']=values
        return finish('verified' if all(grid is not None for grid in values) else 'verified_partial')


def verify_candidate_frozen(source: bytes, *, source_sha256: str, task: dict,
                            scratch_parent: Path, cutoff_unix: float,
                            timeout_seconds: float = 120.0,
                            bwrap_bin: str = '/usr/bin/bwrap',
                            clock: Callable[[], float] = time.time) -> dict:
    """Use the same protected ``tests.py`` and host query path as finalization.

    This is the candidate worker for a prospective treatment. The older
    per-pair worker above remains an offline diagnostic: it is not equivalent
    for transforms that carry state across training calls.
    """
    try:
        from . import eval_opencode_precommit_reconcile_arc2 as protocol
    except ImportError:
        import eval_opencode_precommit_reconcile_arc2 as protocol
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != source_sha256:
        raise ValueError('immutable source hash mismatch')
    if not math.isfinite(cutoff_unix) or timeout_seconds <= 0 or not math.isfinite(timeout_seconds):
        raise ValueError('frozen worker requires finite positive limits')
    projected = sanitize_task(task)
    started = clock()
    tests_source = protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__', str(protocol.ROOT))
    receipt = {
        'source_sha256': source_sha256,
        'task_sha256': projected_task_sha256(projected),
        'verifier_sha256': hashlib.sha256(tests_source.encode()).hexdigest(),
        'verifier': 'frozen_detailed_tests_py_plus_execute_task_solver',
        'started_unix': started, 'cutoff_unix': cutoff_unix,
        'training': [], 'query_execution': [], 'training_ok': False,
        'candidates': None, 'status': 'pending',
        'model_feedback': False, 'query_answers_loaded': False,
    }
    def finish(status: str) -> dict:
        receipt['finished_unix'] = clock()
        receipt['seconds'] = receipt['finished_unix'] - started
        receipt['status'] = status
        if receipt['finished_unix'] > cutoff_unix:
            receipt['status'] = 'run_cutoff'
            receipt['candidates'] = None
        return receipt
    if started >= cutoff_unix:
        return finish('run_cutoff')
    with tempfile.TemporaryDirectory(prefix='passive-frozen-', dir=scratch_parent) as temporary:
        fixture = Path(temporary) / 'task'
        protocol.harness.seed_task_code_workspace(
            projected, fixture, base_url='http://127.0.0.1:1',
            model_id='offline-host-verifier', include_test_inputs=False,
        )
        (fixture / 'solver.py').write_bytes(source)
        (fixture / 'tests.py').write_text(tests_source)
        host_fixture = protocol.create_host_fixture(fixture)
        try:
            result = protocol.execute_task_solver(
                fixture, bwrap_bin=bwrap_bin, sandbox=True,
                sandbox_network_mode='isolated', host_fixture=host_fixture,
                test_inputs=[item['input'] for item in projected['test']],
                timeout_s=timeout_seconds, deadline_unix=cutoff_unix,
            )
        except subprocess.TimeoutExpired:
            return finish('run_cutoff' if clock() >= cutoff_unix else 'verification_timeout')
    receipt['training_ok'] = result.get('training_ok') is True
    restore = result.get('protected_fixture_restore') or {}
    receipt['fixture_re_materialized'] = restore.get('fixture_re_materialized') is True
    receipt['fixture_mutations_detected'] = list(restore.get('mutations_detected') or [])
    if not receipt['fixture_re_materialized']:
        receipt['training_ok'] = False
        return finish('verification_unavailable')
    receipt['training'] = [{'pair_count': len(projected['train']),
                            'status': 'passed' if receipt['training_ok'] else 'failed',
                            'error': result.get('error') if not receipt['training_ok'] else None}]
    if not receipt['training_ok']:
        return finish('training_failed')
    values = result.get('candidates')
    if not isinstance(values, list) or len(values) != len(projected['test']):
        return finish('query_unavailable')
    receipt['candidates'] = values
    receipt['query_execution'] = [
        {'test_index': index, 'status': 'ok' if grid is not None else 'failed'}
        for index, grid in enumerate(values)
    ]
    return finish('verified' if all(grid is not None for grid in values) else 'verified_partial')


def fill_top_two(baseline: list, additions: list) -> list:
    """Retain baseline candidates, then take earliest distinct eligible additions.

    Both inputs contain already validated grids or None. Placeholders must be
    identified from authoritative provenance by the caller, never by comparing a
    grid to [[0]] here. Arrival/verification ordering is frozen by the caller.
    """
    if len(baseline)!=2:
        raise ValueError('exactly two baseline slots are required')
    kept=[]
    for grid in [*baseline,*additions]:
        if grid is not None and grid not in kept:
            kept.append(copy.deepcopy(grid))
            if len(kept)==2:break
    return (kept+[None,None])[:2]
