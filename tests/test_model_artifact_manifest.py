from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from model_artifact_manifest import create_manifest, verify_manifest  # noqa: E402


def test_complete_manifest_round_trip_and_required_files(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "nested").mkdir()
    (root / "nested" / "weights.bin").write_bytes(b"weights")
    manifest = create_manifest(root)
    verified = verify_manifest(
        manifest, root, required_files=("config.json", "nested/weights.bin")
    )
    assert verified == manifest


def test_manifest_detects_content_mutation(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    path = root / "weights.bin"
    path.write_bytes(b"original")
    manifest = create_manifest(root)
    path.write_bytes(b"mutation")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(manifest, root)


def test_manifest_detects_unlisted_and_missing_files(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "weights.bin").write_bytes(b"weights")
    manifest = create_manifest(root)
    (root / "later.json").write_text("{}")
    with pytest.raises(ValueError, match="file set mismatch"):
        verify_manifest(manifest, root)
    (root / "later.json").unlink()
    with pytest.raises(ValueError, match="lacks required"):
        verify_manifest(manifest, root, required_files=("config.json",))


def test_manifest_rejects_wrong_root_and_unsafe_path(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    (root / "weights.bin").write_bytes(b"weights")
    manifest = create_manifest(root)
    with pytest.raises(ValueError, match="root mismatch"):
        verify_manifest(manifest, tmp_path)
    manifest["files"]["../escape"] = manifest["files"].pop("weights.bin")
    with pytest.raises(ValueError, match="unsafe"):
        verify_manifest(manifest, root)
