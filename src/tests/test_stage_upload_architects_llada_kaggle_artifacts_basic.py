from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "stage_upload_architects_llada_kaggle_artifacts",
    ROOT / "scripts" / "stage_upload_architects_llada_kaggle_artifacts.py",
)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def test_dataset_is_private_and_contains_no_query_labels() -> None:
    assert module.DATASET_REF == "jcole75/architects-llada-recursive-nvarc-v2-step16"
    assert all("solution" not in name.lower() for name in module.MODEL_FILES)
    assert all("solution" not in name.lower() for name in module.ADAPTER_FILES)


def test_normalized_tar_is_reproducible(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "b.txt").write_text("b\n", encoding="utf-8")
    (source / "a.txt").write_text("a\n", encoding="utf-8")
    first = tmp_path / "first.tar"
    second = tmp_path / "second.tar"
    module.normalized_tar(source, first)
    module.normalized_tar(source, second)
    assert module.sha256(first) == module.sha256(second)
