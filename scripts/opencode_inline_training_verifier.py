"""Pure host-side training feedback for a future inline OpenCode tool hook.

This is a local mechanism building block. It does not install a plugin, expose
query labels, execute query inputs, or change the final solver escrow.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

try:
    from . import eval_opencode_precommit_reconcile_arc2 as protocol
    from .opencode_early_snapshot_queue import sanitize_task
except ImportError:
    import eval_opencode_precommit_reconcile_arc2 as protocol
    from opencode_early_snapshot_queue import sanitize_task


def verify_training_source(
    source: bytes, *, source_sha256: str, task: dict,
    scratch_parent: Path, timeout_seconds: float = 15.0,
    bwrap_bin: str = '/usr/bin/bwrap',
) -> dict:
    """Run only the frozen detailed training test on immutable source bytes.

    ``unavailable`` means that verification did not return a valid training
    result; it must never be presented to the model as a training failure.
    """
    if not isinstance(source, bytes) or hashlib.sha256(source).hexdigest() != source_sha256:
        raise ValueError('immutable source hash mismatch')
    if not 0 < timeout_seconds <= 120:
        raise ValueError('finite positive timeout required, at most 120 seconds')
    projected = sanitize_task(task)
    started = time.monotonic()
    report = {
        'source_sha256': source_sha256,
        'training_only': True,
        'query_inputs_executed': False,
        'status': 'unavailable',
        'feedback': '',
    }
    try:
        compile(source, 'solver.py', 'exec')
    except (SyntaxError, UnicodeError, ValueError) as exc:
        report['status'] = 'fail'
        report['feedback'] = f'HOST_TRAIN_VERIFY source_sha256={source_sha256} compile_error={type(exc).__name__}: {exc}'[:600]
        report['seconds'] = time.monotonic() - started
        return report
    with tempfile.TemporaryDirectory(prefix='inline-train-', dir=scratch_parent) as temporary:
        fixture = Path(temporary) / 'task'
        protocol.harness.seed_task_code_workspace(
            projected, fixture, base_url='http://127.0.0.1:1',
            model_id='offline-host-verifier', include_test_inputs=False,
        )
        (fixture / 'solver.py').write_bytes(source)
        tests_source = protocol.DETAILED_TRAIN_ONLY_TESTS.replace('__ARC_ROOT__', str(protocol.ROOT))
        (fixture / 'tests.py').write_text(tests_source)
        report['verifier_sha256'] = hashlib.sha256(tests_source.encode()).hexdigest()
        try:
            python_bin = protocol._solver_python_bin(
                sandbox=True, sandbox_network_mode='isolated', sandbox_python_bin=None,
            )
            result = protocol._run_solver_command(
                fixture, [python_bin, 'tests.py'],
                bwrap_bin=bwrap_bin, sandbox=True,
                sandbox_network_mode='isolated', timeout_s=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            report['status'] = 'timeout'
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'[:240]
        else:
            output = (result.stdout + '\n' + result.stderr).strip()
            if result.returncode == 0 and 'TRAINING_ONLY_VERIFICATION=true' in output:
                report['status'] = 'pass'
                report['feedback'] = output[:3000]
            elif 'FAILED on training pairs (training labels only):' in output:
                report['status'] = 'fail'
                report['feedback'] = output[:3000]
            else:
                report['error'] = output[-240:]
    report['seconds'] = time.monotonic() - started
    return report
