from __future__ import annotations

import hashlib
from pathlib import Path

from scripts.experiment_runtime_fingerprint import build_runtime_fingerprint


def test_runtime_fingerprint_covers_environment_and_muon(
    tmp_path: Path,
) -> None:
    requirements = tmp_path / "requirements-gh200.txt"
    requirements.write_text("torch==2.8.0\n", encoding="utf-8")

    fingerprint = build_runtime_fingerprint(
        tmp_path,
        require_muon=True,
    )

    assert fingerprint["python"]["version"]
    assert fingerprint["python"]["executable"]
    assert fingerprint["torch"]["version"]
    assert "torch_build" in fingerprint["cuda"]
    assert "runtime" in fingerprint["cuda"]
    assert "version" in fingerprint["cudnn"]
    assert "nvidia_driver_versions" in fingerprint
    assert isinstance(fingerprint["gpu_devices"], list)
    assert Path(fingerprint["muon"]["module_path"]).name == "muon.py"
    assert len(fingerprint["muon"]["module_sha256"]) == 64
    assert fingerprint["environment_file_sha256"] == {
        "requirements-gh200.txt": hashlib.sha256(
            requirements.read_bytes()
        ).hexdigest()
    }
