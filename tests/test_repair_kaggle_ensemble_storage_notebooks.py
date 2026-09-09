from __future__ import annotations

import copy

from scripts import create_qwen93k_drm_ensemble_notebook as builder
from scripts.repair_kaggle_ensemble_storage_notebooks import repair_notebook


def test_saved_recipe_and_primary_are_preserved_while_drm_storage_is_repaired(monkeypatch):
    # Build an unpatched source, then give it a historical recipe that differs
    # from today's builder default. Repair must retain that exact saved recipe.
    monkeypatch.setattr(builder, "patch_drm_cell", lambda source: source)
    source = builder.build_notebook()
    source["cells"][2]["source"] = [
        line.replace("ENSEMBLE_DRM_GROUP_SIZE = 1", "ENSEMBLE_DRM_GROUP_SIZE = 3")
        for line in source["cells"][2]["source"]
    ]
    untouched = copy.deepcopy(source)
    repaired, receipt = repair_notebook(source)
    assert source == untouched
    assert receipt["nvarc_storage_audit"]["status"] == "PASS"
    assert receipt["solver_recipe_changed"] is False
    assert repaired["metadata"] == source["metadata"]
    changed = receipt["changed_drm_cells"]
    assert len(changed) == 1
    for index, cell in enumerate(source["cells"]):
        if index not in changed:
            assert repaired["cells"][index] == cell
    assert '"DRM_CLEANUP_COMPLETED_COHORTS": "true"' in "".join(
        repaired["cells"][changed[0]]["source"]
    )


def test_repair_does_not_duplicate_the_overlay(monkeypatch):
    monkeypatch.setattr(builder, "patch_drm_cell", lambda source: source)
    original = builder.build_notebook()
    first, _ = repair_notebook(original)
    second, _ = repair_notebook(first)
    assert first == second
