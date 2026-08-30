from __future__ import annotations

import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "build_nvarc_pretraining.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("build_nvarc_pretraining", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_list_dataset_files_ignores_kaggle_cli_warning(monkeypatch) -> None:
    module = _load_script_module()
    output = """Warning: Looks like you're using an outdated `kaggle` version
Next Page Token = opaque-token
name,size,creationDate
arc2_training/data-00000-of-00001.arrow,300320304,2025-11-13 21:48:23.419000
"""
    monkeypatch.setattr(module, "_run", lambda _command: output)

    assert module._list_dataset_files("sorokin/nvarc-augmented-puzzles") == [
        {
            "name": "arc2_training/data-00000-of-00001.arrow",
            "size": "300320304",
            "creationDate": "2025-11-13 21:48:23.419000",
        }
    ]
