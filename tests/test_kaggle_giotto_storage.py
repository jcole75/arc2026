from __future__ import annotations

import hashlib
import sys
import types

import pytest
from scripts.kaggle_giotto_storage import (
    giotto_overlay_source, patch_giotto_setup_cell, patch_standalone_giotto_run_cell,
)
from scripts.repair_kaggle_giotto_storage_notebook import repair_notebook


def test_unknown_pipeline_is_rejected_without_modifying_runtime(tmp_path):
    target = tmp_path / "src/modules/pipeline_orchestrator.py"
    target.parent.mkdir(parents=True)
    original = b"# unexpected pipeline version\n"
    target.write_bytes(original)
    scope = {}
    exec(giotto_overlay_source(), scope)
    with pytest.raises(RuntimeError, match="runtime changed"):
        scope["install_ensemble_giotto_storage"](tmp_path)
    assert target.read_bytes() == original
    assert not (tmp_path / "giotto_storage_overlay.json").exists()


def _fixture_runtime(tmp_path, scope):
    originals = {}
    for item in scope["_GIOTTO_STORAGE_FILES"]:
        target = tmp_path / "src/modules" / item["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        original = ("# fixture " + item["filename"] + "\n").encode()
        target.write_bytes(original)
        item["original_sha256"] = hashlib.sha256(original).hexdigest()
        originals[target] = original
    return originals


def test_verified_overlay_replaces_only_its_targets_and_writes_receipt(tmp_path):
    target = tmp_path / "src/modules/pipeline_orchestrator.py"
    scope = {}
    exec(giotto_overlay_source(), scope)
    _fixture_runtime(tmp_path, scope)
    sibling = target.parent / "keep.py"
    sibling.write_text("# unchanged dependency\n")
    # The fixture stands in for a hash-verified mounted runtime. Production
    # embeds the independently checked published module hash.
    receipt = scope["install_ensemble_giotto_storage"](tmp_path)
    for item in receipt["files"]:
        installed = target.parent / item["filename"]
        assert hashlib.sha256(installed.read_bytes()).hexdigest() == item["patched_sha256"]
    assert sibling.read_text() == "# unchanged dependency\n"
    assert (tmp_path / "giotto_storage_overlay.json").is_file()
    assert not list(target.parent.glob("*.storage-tmp"))


def test_unknown_second_file_cannot_partially_patch_first_file(tmp_path):
    scope = {}
    exec(giotto_overlay_source(), scope)
    originals = _fixture_runtime(tmp_path, scope)
    second = list(originals)[1]
    second.write_bytes(b"# unexpected executor\n")
    with pytest.raises(RuntimeError, match="runtime changed"):
        scope["install_ensemble_giotto_storage"](tmp_path)
    first = next(iter(originals))
    assert first.read_bytes() == originals[first]
    assert not (tmp_path / "giotto_storage_overlay.json").exists()


def test_giotto_install_precedes_runtime_ready_in_hidden_branch():
    source = '''import os
if hidden:
    try:
        SECONDARY_RUNTIME_READY = True
    except Exception:
        SECONDARY_RUNTIME_READY = False
'''
    patched = patch_giotto_setup_cell(source)
    assert patched.index("        install_ensemble_giotto_storage(runtime_root)") < patched.index(
        "        SECONDARY_RUNTIME_READY = True"
    )
    assert patch_giotto_setup_cell(patched) == patched


def test_giotto_patch_rejects_changed_extraction_contract():
    with pytest.raises(ValueError, match="completion point changed"):
        patch_giotto_setup_cell("runtime_ready = True\n")


def test_verified_overlay_is_idempotent(tmp_path):
    scope = {}
    exec(giotto_overlay_source(), scope)
    _fixture_runtime(tmp_path, scope)
    first = scope["install_ensemble_giotto_storage"](tmp_path)
    assert scope["install_ensemble_giotto_storage"](tmp_path) == first


def test_standalone_reinstalls_after_second_copy_and_restores_hook(tmp_path, monkeypatch):
    source = patch_standalone_giotto_run_cell("# Run main pipeline\nfrom src import main\nmain.main()\n")
    overlay, launch = source.split("# Standalone Giotto storage bootstrap", 1)
    scope = {}
    exec(overlay, scope)
    originals = _fixture_runtime(tmp_path, scope)
    monkeypatch.chdir(tmp_path)
    events = []

    def verify_installed():
        for item in scope["_GIOTTO_STORAGE_FILES"]:
            target = tmp_path / "src/modules" / item["filename"]
            assert hashlib.sha256(target.read_bytes()).hexdigest() == item["patched_sha256"]

    def copy_again():
        events.append("copy")
        for target, original in originals.items():
            target.write_bytes(original)
        return True

    utils = types.ModuleType("src.modules.utils")
    utils.copy_code_from_dataset = copy_again

    def run_main():
        verify_installed()
        assert utils.copy_code_from_dataset() is True
        verify_installed()
        events.append("workers-ready")
        raise RuntimeError("simulated pipeline failure")

    src = types.ModuleType("src")
    modules = types.ModuleType("src.modules")
    src.modules = modules
    src.main = types.SimpleNamespace(main=run_main)
    modules.utils = utils
    for name, module in (("src", src), ("src.modules", modules), ("src.modules.utils", utils)):
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("src.main", "src.modules.pipeline_orchestrator", "src.modules.distributed_executor"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(RuntimeError, match="simulated pipeline failure"):
        exec(launch, scope)
    assert events == ["copy", "workers-ready"]
    assert utils.copy_code_from_dataset is copy_again
    assert scope["_gs_os"].environ["GIOTTO_CLEANUP_AFTER_PERSIST"] == "true"
    monkeypatch.delenv("GIOTTO_CLEANUP_AFTER_PERSIST")


def test_standalone_preserves_recipe_and_rejects_unknown_launch():
    notebook = {"cells": [
        {"cell_type": "code", "source": ["import os\nos.environ['GIOTTO_NUM_EPOCHS'] = '1'\n"]},
        {"cell_type": "code", "source": ["# Run main pipeline\nfrom src import main\nmain.main()\n"]},
    ]}
    repaired, receipt = repair_notebook(notebook)
    assert repaired["cells"][0]["source"] == notebook["cells"][0]["source"]
    assert receipt["changed_cells"] == [1]
    assert receipt["solver_recipe_changed"] is False
    assert repair_notebook(repaired)[0] == repaired
    with pytest.raises(ValueError, match="launch contract changed"):
        patch_standalone_giotto_run_cell("from src import main\nmain.main(custom=True)\n")
