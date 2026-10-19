"""Reproduce the NVARC-to-vLLM path leak in real CPU child processes."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import repair_arcsmith_nvarc_runtime_20260925 as repair

ROOT = Path(__file__).resolve().parents[1]


class ServerCaptured(Exception):
    pass


@pytest.mark.parametrize('fixed,broken_wheelhouse', [(False, False), (True, False), (True, True)])
def test_actual_server_environment_and_import_gate(tmp_path, monkeypatch, fixed, broken_wheelhouse):
    notebook = json.loads((ROOT / 'notebooks/arc2026-nvarc-arcsmith-public-eval-repair-20260925.ipynb').read_text())
    runtime = repair.source(notebook['cells'][-1])
    if fixed:
        runtime = repair.isolate_vllm_environment(runtime)
    server = repair.function(runtime, 'start_server')
    site = tmp_path / 'server_site'
    site.mkdir()
    for name in ('transformers', 'vllm'):
        (site / name).mkdir()
        (site / name / '__init__.py').write_text('')
    poison = tmp_path / 'pip_install_unsloth_flash_patch'
    (poison / 'scipy').mkdir(parents=True)
    (poison / 'scipy/__init__.py').write_text("raise ImportError('incompatible utility SciPy')\n")
    if broken_wheelhouse:
        (site / 'scipy').mkdir()
        (site / 'scipy/__init__.py').write_text("raise ImportError('broken server wheelhouse')\n")
    monkeypatch.setenv('PYTHONPATH', str(poison))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    calls, receipts = [], {}

    def capture(cmd, **kwargs):
        calls.append(kwargs['env'])
        kwargs['stdout'].close()
        raise ServerCaptured()

    scope = {
        'os': os, 'sys': sys, 'json': json, 'WORK': tmp_path, 'STATE': {},
        'prepare_cuda_linker': lambda env: env,
        'subprocess': SimpleNamespace(run=subprocess.run, Popen=capture, STDOUT=subprocess.STDOUT),
        'write_json': lambda name, value: receipts.update({name: value}),
        'SERVER_PORT': 8042, 'MODEL_ID': 'test',
        'SETTINGS': {'tensor_parallel_size': 4, 'server_context_tokens': 262144,
                     'max_num_seqs': 16, 'max_batched_tokens': 8192,
                     'kv_cache_bytes': 8589934592, 'mtp_tokens': 2,
                     'skip_trtllm_artifact_probe': True},
    }
    exec(compile(server, '<actual-start-server>', 'exec'), scope)
    if broken_wheelhouse:
        with pytest.raises(RuntimeError, match='server import preflight failed'):
            scope['start_server'](tmp_path / 'model', site, {}, 1)
        assert not calls
        assert receipts['SERVER_IMPORT_PREFLIGHT.json']['returncode'] != 0
        assert 'broken server wheelhouse' in receipts['SERVER_IMPORT_PREFLIGHT.json']['stderr']
        return
    with pytest.raises(ServerCaptured):
        scope['start_server'](tmp_path / 'model', site, {}, 1)
    assert len(calls) == 1
    observed = subprocess.run(
        [sys.executable, '-c', 'import scipy; from scipy.optimize import linear_sum_assignment; print(scipy.__file__)'],
        env=calls[0], capture_output=True, text=True, timeout=30,
    )
    if fixed:
        assert calls[0]['PYTHONPATH'] == str(site)
        assert calls[0]['PYTHONSAFEPATH'] == calls[0]['PYTHONNOUSERSITE'] == '1'
        assert observed.returncode == 0, observed.stderr
        assert str(poison) not in observed.stdout
        assert receipts['SERVER_IMPORT_PREFLIGHT.json']['returncode'] == 0
        assert 'scipy' in receipts['SERVER_IMPORT_PREFLIGHT.json']['stdout']
    else:
        assert observed.returncode != 0
        assert 'incompatible utility SciPy' in observed.stderr
    # The isolation applies only to the child, preserving the NVARC environment.
    assert os.environ['PYTHONPATH'] == str(poison)
