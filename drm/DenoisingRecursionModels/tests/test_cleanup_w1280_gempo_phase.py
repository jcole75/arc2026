import hashlib
import json

import pytest

from scripts.cleanup_w1280_gempo_phase import cleanup


def _run(tmp_path, name, complete=True, bad_hash=False):
    root = tmp_path / name
    (root / "arm").mkdir(parents=True)
    model = root / "arm" / "step_25"
    model.write_bytes(name.encode())
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if bad_hash:
        digest = "0" * 64
    (root / "summary.json").write_text(json.dumps({"result": {"checkpoint": str(model), "checkpoint_sha256": digest}}))
    if complete:
        (root / "COMPLETE").touch()
    return root, model


def test_removes_only_hash_verified_terminal_models(tmp_path):
    a, model_a = _run(tmp_path, "a")
    b, model_b = _run(tmp_path, "b")
    result = cleanup([a, b], tmp_path / "cleanup.json")
    assert not model_a.exists() and not model_b.exists()
    assert result["bytes_removed"] == 2
    assert (a / "summary.json").is_file()


def test_fails_closed_on_incomplete_or_hash_mismatch(tmp_path):
    incomplete, model = _run(tmp_path, "incomplete", complete=False)
    with pytest.raises(ValueError, match="not terminal"):
        cleanup([incomplete], tmp_path / "out.json")
    assert model.exists()
    bad, bad_model = _run(tmp_path, "bad", bad_hash=True)
    with pytest.raises(ValueError, match="hash mismatch"):
        cleanup([bad], tmp_path / "out.json")
    assert bad_model.exists()
