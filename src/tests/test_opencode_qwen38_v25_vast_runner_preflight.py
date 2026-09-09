from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_opencode_qwen38_v25_vast_bundle as bundle_builder  # noqa: E402


RUNNER_NAME = "run_vast_qwen38_v25_execution_fix_l4x4_20260907.sh"
FROZEN_RUNTIME = (
    ROOT
    / "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/visible_output/qwen38-runtime"
)


def _test_root(tmp_path: Path) -> Path:
    external_root = Path("/media/jcole75/8T/arc2026-runs")
    if external_root.is_dir():
        return Path(tempfile.mkdtemp(prefix="opencode-v25-preflight-", dir=external_root))
    return tmp_path


def test_v25_runner_preflight_executes_exact_runtime_hash_gate(tmp_path: Path) -> None:
    """Run the runner's real hash gate before any rental or GPU setup."""
    test_root = _test_root(tmp_path)
    owns_test_root = test_root != tmp_path
    try:
        bundle = bundle_builder.build_bundle(test_root / "bundle")
        env = os.environ.copy()
        env.update(
            {
                "V25_PREFLIGHT_ONLY": "1",
                "V25_VAST_BUNDLE": str(bundle),
                "V25_VAST_RUNTIME": str(FROZEN_RUNTIME),
                "V25_VAST_ROOT": str(test_root / "run"),
            }
        )
        result = subprocess.run(
            ["bash", str(bundle / RUNNER_NAME)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"runner preflight failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert "v25 bundle/runtime hash preflight passed" in result.stdout
        assert "v25 actual fallback main selected 4 tasks / 8 queries" in result.stdout
    finally:
        if owns_test_root:
            shutil.rmtree(test_root, ignore_errors=True)
