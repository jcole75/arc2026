import importlib.util
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stageonly_builder', ROOT / 'scripts/prepare_stagealigned_grpo_stageonly_control_20260907.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def command(text, prefix):
    return shlex.split(next(line for line in text.splitlines() if line.startswith(prefix)))


def test_stage_routing_is_the_only_generation_change(tmp_path):
    out = tmp_path / 'bundle'
    plan = builder.build(out)
    source = (ROOT / 'eval_out' / builder.MATCHED_SOURCE_NAME / 'run_one.sh').read_text()
    actual = (out / 'run_one.sh').read_text()
    expected = command(source, 'ARC_OPENCODE_SAMPLING_SEED=')
    changed = command(actual, 'ARC_OPENCODE_SAMPLING_SEED=')
    for flag, value in (
        ('--pseudocode-base-url', 'http://127.0.0.1:8001'),
        ('--pseudocode-model-id', '$served'),
        ('--pseudocode-code-seed-base-url', 'http://127.0.0.1:8001'),
        ('--pseudocode-code-seed-model-id', 'qwen38-nvfp4-base'),
    ):
        index = changed.index(flag)
        assert changed[index+1] == value
        del changed[index:index+2]
    assert changed == expected
    expected = command(source, 'sudo docker run')
    changed = command(actual, 'sudo docker run')
    index = changed.index('--label') + 1
    changed[index] = expected[index]
    assert changed == expected
    assert plan['comparison']['frozen_before_current_adapter_scored'] is True
    for manifest in ('SHA256SUMS', 'HOST_ONLY_SHA256SUMS'):
        subprocess.run(['sha256sum', '-c', '--quiet', manifest], cwd=out, check=True)
    deployed = (out / 'SHA256SUMS').read_text()
    assert 'local_scoring/' not in deployed and 'finalize_local.py' not in deployed
    for script in out.glob('*.sh'):
        subprocess.run(['bash', '-n', str(script)], check=True)
