from __future__ import annotations

import json

import pytest

import evaluate_checkpoint


def test_atomic_json_publication_replaces_only_with_complete_payload(tmp_path):
    destination = tmp_path / "metrics.json"
    destination.write_text('{"old": true}\n')

    evaluate_checkpoint._atomic_write_json(
        destination,
        {"metrics": {"ARC/pass@2": 0.25}},
    )

    assert json.loads(destination.read_text()) == {
        "metrics": {"ARC/pass@2": 0.25}
    }
    assert list(tmp_path.glob("metrics.json.tmp-*")) == []


def test_atomic_json_failure_preserves_prior_artifact_and_cleans_temp(
    tmp_path,
    monkeypatch,
):
    destination = tmp_path / "metrics.json"
    original = b'{"old": true}\n'
    destination.write_bytes(original)

    def fail_after_partial_write(_payload, handle, **_kwargs):
        handle.write('{"partial":')
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(evaluate_checkpoint.json, "dump", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_checkpoint._atomic_write_json(destination, {"new": True})

    assert destination.read_bytes() == original
    assert list(tmp_path.glob("metrics.json.tmp-*")) == []
