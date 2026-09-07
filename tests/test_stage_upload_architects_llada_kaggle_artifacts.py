from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/stage_upload_architects_llada_kaggle_artifacts.py"
SPEC = importlib.util.spec_from_file_location("stage_llada_kaggle", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_manifest(payload: Path) -> dict[str, object]:
    return {
        "format_version": 1,
        "dataset_ref": MODULE.DATASET_REF,
        "visibility": "private",
        "purpose": MODULE.PACKAGE_PURPOSE,
        "model": {
            "name": "Fraser/LLaDA-8B-Recursive-ARC",
            "model_safetensors_bytes": MODULE.EXPECTED_MODEL_BYTES,
            "model_safetensors_sha256": MODULE.EXPECTED_MODEL_SHA256,
            "license": "MIT",
        },
        "adapter": {
            "source": MODULE.ADAPTER_SOURCE,
            "source_manifest_sha256": MODULE.EXPECTED_ADAPTER_MANIFEST_SHA256,
        },
        "runtime": {
            "transformers": "4.57.0",
            "peft": "0.20.0",
            "source_receipt_sha256": MODULE.EXPECTED_RUNTIME_RECEIPT_SHA256,
        },
        "contains_query_labels": False,
        "files": {
            payload.name: {
                "bytes": payload.stat().st_size,
                "sha256": _sha256(payload),
            }
        },
    }


def _write_stage(stage: Path, manifest: dict[str, object]) -> None:
    metadata = {
        "title": MODULE.DATASET_TITLE,
        "id": MODULE.DATASET_REF,
        "licenses": [{"name": "MIT"}],
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    manifest_path = stage / "PACKAGE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    names = sorted(["PACKAGE_MANIFEST.json", *manifest["files"]])
    (stage / "SHA256SUMS").write_text(
        "".join(f"{_sha256(stage / name)}  {name}\n" for name in names),
        encoding="utf-8",
    )


@pytest.fixture
def stage(tmp_path: Path) -> Path:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"exact-payload")
    _write_stage(tmp_path, _valid_manifest(payload))
    return tmp_path


def test_verify_stage_accepts_exact_identity_and_payload(stage: Path) -> None:
    manifest = MODULE.verify_stage(stage)
    assert manifest["dataset_ref"] == MODULE.DATASET_REF
    assert manifest["contains_query_labels"] is False


def test_verify_stage_rejects_dataset_metadata_drift(stage: Path) -> None:
    metadata_path = stage / "dataset-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["title"] += " drift"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata identity drift"):
        MODULE.verify_stage(stage)


def test_verify_stage_rejects_adapter_provenance_drift(stage: Path) -> None:
    manifest_path = stage / "PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    drifted = copy.deepcopy(manifest)
    drifted["adapter"]["source_manifest_sha256"] = "0" * 64
    _write_stage(stage, drifted)
    with pytest.raises(ValueError, match="adapter provenance drift"):
        MODULE.verify_stage(stage)


def test_verify_stage_rejects_query_labels(stage: Path) -> None:
    manifest_path = stage / "PACKAGE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["contains_query_labels"] = True
    _write_stage(stage, manifest)
    with pytest.raises(ValueError, match="label-safety drift"):
        MODULE.verify_stage(stage)
