import json

import pytest

from scripts.summarize_w1280_gempo_replication import summarize


def _write(root, seed, delta):
    root.mkdir()
    (root / "COMPLETE").touch()
    source = {f"pass@{k}": 0.31 for k in (1, 2, 5, 8)}
    result = {key: value + delta for key, value in source.items()}
    row = {
        "status": "complete",
        "source_seed": seed,
        "settings": {"steps": 25, "token_objective": "gempo"},
        "source": {"combined": source},
        "result": {"combined": result},
        "delta_vs_source": {key: delta for key in source},
    }
    (root / "summary.json").write_text(json.dumps(row))


def test_requires_replication_before_opening_larger_airv_gate(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, 0, 0.01)
    _write(b, 1, 0.02)
    result = summarize([a, b])
    assert result["verdict"] == "replicated_improvement"
    assert result["larger_airv_gate"] is True


def test_classifies_seed_dependent_and_rejects_incomplete(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, 0, 0.01)
    _write(b, 1, -0.01)
    assert summarize([a, b])["verdict"] == "seed_dependent"
    (b / "COMPLETE").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        summarize([a, b])
