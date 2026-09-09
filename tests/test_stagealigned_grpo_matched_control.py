import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('matched_control_builder', ROOT / 'scripts/prepare_stagealigned_grpo_matched_control_20260907.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def command(text, starts):
    return shlex.split(next(line for line in text.splitlines() if line.startswith(starts)))


def test_control_changes_only_inference_alias_and_bookkeeping(tmp_path):
    out = tmp_path / 'bundle'
    builder.build(out)
    source = (ROOT / 'eval_out' / builder.SOURCE_NAME / 'run_one.sh').read_text()
    control = (out / 'run_one.sh').read_text()
    orig = command(source, 'ARC_OPENCODE_SAMPLING_SEED=')
    new = command(control, 'ARC_OPENCODE_SAMPLING_SEED=')
    position = orig.index('--model-id') + 1
    assert orig[position] == '$served'
    assert new[position] == 'qwen38-nvfp4-base'
    new[position] = orig[position]
    assert orig == new
    orig_server = command(source, 'sudo docker run')
    new_server = command(control, 'sudo docker run')
    position = orig_server.index('--label') + 1
    new_server[position] = orig_server[position]
    assert orig_server == new_server
    assert '--enable-lora' in new_server
    assert '$served=/models/adapter' in new_server
    for path in out.glob('*.sh'):
        subprocess.run(['bash', '-n', str(path)], check=True)


def test_deployable_manifest_excludes_host_solutions(tmp_path):
    out = tmp_path / 'bundle'
    builder.build(out)
    deployed = {}
    for name in ('SHA256SUMS', 'HOST_ONLY_SHA256SUMS'):
        entries = dict((line.split('  ', 1)[1], line.split('  ', 1)[0])
                       for line in (out / name).read_text().splitlines())
        for path, sha in entries.items():
            assert hashlib.sha256((out / path).read_bytes()).hexdigest() == sha
        deployed[name] = set(entries)
    assert not deployed['SHA256SUMS'] & deployed['HOST_ONLY_SHA256SUMS']
    assert deployed['HOST_ONLY_SHA256SUMS'] == {'local_scoring/solutions.json', 'finalize_local.py'}
    tasks = json.loads((out / 'data/challenges.json').read_text())
    assert len(tasks) == 15
    assert all(set(query) == {'input'} for task in tasks.values() for query in task['test'])


def test_waiter_requires_terminal_success_and_preserves_live_job(tmp_path):
    out = tmp_path / 'bundle'
    builder.build(out)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    # A terminal failed predecessor must fail before execing or creating a run.
    systemctl = bin_dir / 'systemctl'
    systemctl.write_text('#!/bin/sh\nprintf "failed\\n"\n')
    systemctl.chmod(0o755)
    import os
    result = subprocess.run(['bash', str(out / 'wait_and_run.sh'), str(out), '/unused'],
                            env={**os.environ, 'PATH': str(bin_dir) + ':' + os.environ['PATH']},
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert 'Preceding adapter evaluation failed' in result.stderr
    assert not list(out.glob('*FROZEN*'))
