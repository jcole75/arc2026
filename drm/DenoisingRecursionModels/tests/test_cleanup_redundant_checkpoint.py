import hashlib
import json

import pytest

from scripts.cleanup_redundant_checkpoint import cleanup


def test_cleanup_requires_artifacts_and_records_hash(tmp_path):
    checkpoint = tmp_path / "step_50"
    checkpoint.write_bytes(b"checkpoint payload")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")
    output = tmp_path / "cleanup.json"
    expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    result = cleanup(
        checkpoint,
        expected_sha256=expected,
        required_artifacts=[artifact],
        output=output,
        reason="redundant after ensemble audit",
    )
    assert result["status"] == "complete"
    assert not checkpoint.exists()
    assert json.loads(output.read_text())["checkpoint_sha256"] == expected
    assert cleanup(
        checkpoint,
        expected_sha256=expected,
        required_artifacts=[artifact],
        output=output,
        reason="ignored on idempotent replay",
    ) == result


def test_cleanup_fails_before_delete_on_hash_mismatch(tmp_path):
    checkpoint = tmp_path / "step_50"
    checkpoint.write_bytes(b"keep me")
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        cleanup(
            checkpoint,
            expected_sha256="0" * 64,
            required_artifacts=[artifact],
            output=tmp_path / "cleanup.json",
            reason="test",
        )
    assert checkpoint.exists()
