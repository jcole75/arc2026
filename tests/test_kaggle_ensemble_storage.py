from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.kaggle_ensemble_storage import (
    audit_nvarc_storage_policy,
    drm_overlay_source,
    patch_drm_cell,
)


def test_unknown_runtime_is_rejected_before_any_files_change(tmp_path):
    runner = tmp_path / "kaggle_drm_runner.py"
    runner.write_text("# unexpected dataset version\n")
    helper = tmp_path / "drm_runtime_retention.py"
    helper.write_text("# existing helper\n")
    namespace = {"Path": Path, "json": json}
    exec(drm_overlay_source(), namespace)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(RuntimeError, match="runtime changed"):
        namespace["install_ensemble_drm_retention"](tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_missing_patch_point_fails_before_returning_a_partial_patch():
    with pytest.raises(ValueError, match="patch point changed"):
        patch_drm_cell("def ensemble_drm_main() -> int:\n    return 0\n")


def test_patch_survives_authoritative_parent_environment_reset():
    from scripts.create_qwen93k_drm_ensemble_notebook import _drm_cell

    source = "".join(_drm_cell()["source"])
    assert source.count('"DRM_CLEANUP_COMPLETED_COHORTS": "true"') == 1
    assert source.index("    install_ensemble_drm_retention(drm_root)") < source.index(
        "    ensure_dependencies()", source.index("def ensemble_drm_main")
    )
    assert patch_drm_cell(source) == source


@pytest.mark.parametrize("changed", ['save_strategy="steps"', 'save_strategy="epoch"'])
def test_nvarc_policy_rejects_accumulating_trainer_checkpoints(changed):
    source = '''%%writefile solver.py
def make_train_args():
    return dict(save_strategy="no", eval_strategy="no", logging_strategy="no")
'''
    notebook = {"cells": [{"cell_type": "code", "source": source.splitlines(keepends=True)}]}
    assert audit_nvarc_storage_policy(notebook)["status"] == "PASS"
    notebook["cells"][0]["source"] = source.replace('save_strategy="no"', changed).splitlines(keepends=True)
    with pytest.raises(ValueError, match="disable checkpoint"):
        audit_nvarc_storage_policy(notebook)


def test_nvarc_policy_rejects_explicit_adapter_save_even_with_trainer_saves_disabled():
    source = '''def make_train_args():
    return dict(save_strategy="no", eval_strategy="no", logging_strategy="no")
def train(model):
    model.save_pretrained("adapter")
'''
    with pytest.raises(ValueError, match="explicit model/state saves"):
        audit_nvarc_storage_policy({"cells": [{"cell_type": "code", "source": [source]}]})
