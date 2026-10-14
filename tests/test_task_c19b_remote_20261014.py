"""Checkpoint gate rejects interrupted or wrong-revision model inventory."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import task_c19b_remote_20261014 as retry


def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(retry, "EXPECTED_SAFETENSORS_BYTES", 8)
    (tmp_path / "one.safetensors").write_bytes(b"12345678")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "one.safetensors"}}))
    return dict(repo="public/model", revision="frozen", files=[dict(name=p.name,size=p.stat().st_size)
                                                             for p in tmp_path.iterdir()])


def test_complete_inventory(tmp_path, monkeypatch):
    manifest=fixture(tmp_path,monkeypatch)
    receipt=retry.verify_download(tmp_path,manifest)
    assert receipt["verified"] and receipt["safetensors_bytes"] == 8


@pytest.mark.parametrize("damage", ["missing", "truncated", "extra_bytes"])
def test_interrupted_download_does_not_pass(tmp_path, monkeypatch, damage):
    manifest=fixture(tmp_path,monkeypatch)
    path=tmp_path/"one.safetensors"
    if damage=="missing": path.unlink()
    else: path.write_bytes(b"12" if damage=="truncated" else b"123456789")
    with pytest.raises(RuntimeError,match="incomplete checkpoint"):
        retry.verify_download(tmp_path,manifest)


def test_index_cannot_reference_an_unverified_shard(tmp_path, monkeypatch):
    manifest=fixture(tmp_path,monkeypatch)
    path=tmp_path/"model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map":{"x":"bad.safetensors"}}))
    for row in manifest["files"]:
        if row["name"]==path.name: row["size"]=path.stat().st_size
    with pytest.raises(RuntimeError,match="unverified index"):
        retry.verify_download(tmp_path,manifest)
