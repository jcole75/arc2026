from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


def load_module() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / "create_nvarc93k_visible_lpt_notebook.py"
    spec = importlib.util.spec_from_file_location("create_nvarc93k_visible_lpt_notebook", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_candidate_is_hash_gated_and_uses_label_safe_visible_lpt() -> None:
    assert MODULE.sha256(MODULE.SOURCE) == MODULE.EXPECTED_SOURCE_SHA256
    assert MODULE.sha256(MODULE.EVIDENCE) == MODULE.EXPECTED_EVIDENCE_SHA256
    notebook = json.loads(MODULE.OUTPUT.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][6]["source"])
    assert "longest-processing-time scheduling" in source
    assert "key=lambda key: (-visible_task_cells(data[key]), key)" in source
    assert 'for field in ("input", "output")' in source
    assert 'grid = query.get("input", [])' in source
    assert 'query.get("output"' not in source


def test_candidate_preserves_primary_settings_and_atomic_watcher() -> None:
    source = MODULE.OUTPUT.read_text(encoding="utf-8")
    assert "TRAIN_AUG_PERMUTE_N = 4" in source
    assert "INFERENCE_AUG_PERMUTE_N = 2" in source
    assert 'KGMON_RESCORING_MODE = \\"both\\"' in source
    assert "process = subprocess.Popen" in source
    assert "signature != last_signature" in source
