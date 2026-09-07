from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import monitor_audit_qwen38_kaggle_v23_visible_l4_smoke_20260831 as monitor  # noqa: E402


def _remote_fixture(tmp_path: Path) -> Path:
    code_file = "opencode-qwen3-8-l4x4-v23-coverage.ipynb"
    shutil.copy2(monitor.NOTEBOOK, tmp_path / code_file)
    (tmp_path / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": monitor.SLUG,
                "machine_shape": "NvidiaL4",
                "is_private": True,
                "enable_internet": False,
                "code_file": code_file,
            }
        )
        + "\n"
    )
    return tmp_path


def test_exact_pulled_source_identity_passes(tmp_path: Path) -> None:
    identity = monitor._verify_remote_source(_remote_fixture(tmp_path))
    assert identity["cell_source_sha256"] == (
        "6e64541f3c84cc23028712ae026ad194e81c3568187c95040eae9d5d07dc6fcf"
    )
    assert identity["arc2026_v23_coverage"]["plan_sha256"] == monitor.EXPECTED_HASHES[
        monitor.PLAN
    ]


def test_wrong_machine_shape_fails(tmp_path: Path) -> None:
    root = _remote_fixture(tmp_path)
    metadata_path = root / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["machine_shape"] = "Gpu"
    metadata_path.write_text(json.dumps(metadata) + "\n")
    with pytest.raises(RuntimeError, match="not NvidiaL4"):
        monitor._verify_remote_source(root)


def test_status_parser_accepts_current_cli_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    class Result:
        stdout = (
            'jcole75/opencode-qwen3-8-l4x4-v23-coverage has status '
            '"KernelWorkerStatus.RUNNING"\n'
        )
        stderr = ""

    monkeypatch.setattr(monitor, "_command", lambda *_args, **_kwargs: Result())
    status, raw = monitor._status()
    assert status == "RUNNING"
    assert "KernelWorkerStatus.RUNNING" in raw
