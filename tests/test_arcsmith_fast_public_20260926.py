"""CPU-only checks for the reduced-augmentation public ARCsmith validation.

The public panel is a runtime/coverage check.  Its smaller NVARC workload must
be selected only by the public-validation switch; a competition rerun with
stale public environment variables must retain the full repaired recipe.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import repair_arcsmith_nvarc_runtime_20260925 as repair


AUDIT = ROOT / "work" / "arcsmith_score625_audit_20260925"
pytestmark = pytest.mark.skipif(
    not (AUDIT / "nvarc-arcsmith-l4x4/source.ipynb").is_file()
    or not (AUDIT / "nvarc93k-5e5-primary-2e5-unattempted-fill-20260921/source.ipynb").is_file(),
    reason="requires the saved, version-verified Kaggle source snapshots",
)


@pytest.fixture(scope="module")
def audited_notebooks():
    ensemble = json.loads((AUDIT / "nvarc-arcsmith-l4x4/source.ipynb").read_text())
    reference = json.loads(
        (AUDIT / "nvarc93k-5e5-primary-2e5-unattempted-fill-20260921/source.ipynb").read_text()
    )
    return ensemble, reference


@pytest.fixture(scope="module")
def fast_public_notebook(audited_notebooks):
    ensemble, reference = audited_notebooks
    return repair.repair(
        ensemble,
        reference,
        public_eval=True,
        isolate_vllm=True,
        fast_public=True,
    )


@pytest.fixture(scope="module")
def ordinary_notebook(audited_notebooks):
    ensemble, reference = audited_notebooks
    return repair.repair(
        ensemble,
        reference,
        public_eval=True,
        isolate_vllm=True,
        fast_public=False,
    )


def _settings_source(notebook):
    return repair.writefiles(notebook)["settings.py"]


def _load_settings(source: str, monkeypatch, mode: str):
    """Execute only settings.py with an inert runtime_compat module."""
    for key in (
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_INLINE_PUBLIC_VALIDATION",
        "ARC_INLINE_PRIMARY_TASK_IDS",
        "ARC_INLINE_PRIMARY_STOP",
        "ARC_INLINE_CHALLENGES",
    ):
        monkeypatch.delenv(key, raising=False)
    if mode == "public":
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "false")
        monkeypatch.setenv("ARC_INLINE_PUBLIC_VALIDATION", "1")
        monkeypatch.setenv("ARC_INLINE_PRIMARY_TASK_IDS", '["0934a4d8", "36a08778", "981571dc"]')
        monkeypatch.setenv("ARC_INLINE_PRIMARY_STOP", "9999999999")
        monkeypatch.setenv("ARC_INLINE_CHALLENGES", "/tmp/public-challenges.json")
    elif mode == "hidden-stale-public":
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
        # These emulate leftovers from a visible run.  Hidden mode must ignore
        # them rather than select the public panel or reduced augmentation.
        monkeypatch.setenv("ARC_INLINE_PUBLIC_VALIDATION", "1")
        monkeypatch.setenv("ARC_INLINE_PRIMARY_TASK_IDS", "[\"stale-public\"]")
        monkeypatch.setenv("ARC_INLINE_PRIMARY_STOP", "1")
        monkeypatch.setenv("ARC_INLINE_CHALLENGES", "/tmp/stale-public.json")
    elif mode != "ordinary":
        raise ValueError(mode)

    fake_runtime_compat = ModuleType("runtime_compat")
    monkeypatch.setitem(sys.modules, "runtime_compat", fake_runtime_compat)
    namespace = {"__name__": "settings"}
    exec(compile(source, "settings.py", "exec"), namespace)
    return namespace


def _augmentation_tuple(settings):
    return (
        settings["TRAIN_AUG_PERMUTE_N"],
        settings["TRAIN_AUG_EXACT_COUNT"],
        settings["train_aug_count"](),
        settings["INFERENCE_AUG_PERMUTE_N"],
        settings["INFERENCE_AUG_EXACT_COUNT"],
        settings["inference_aug_count"](),
        settings["RESCORE_AUG_PERMUTE_N"],
        settings["RESCORE_AUG_EXACT_COUNT"],
        settings["rescore_aug_count"](),
    )


def test_fast_public_settings_are_reduced_only_in_public_mode(fast_public_notebook, monkeypatch):
    source = _settings_source(fast_public_notebook)
    public = _load_settings(source, monkeypatch, "public")
    hidden = _load_settings(source, monkeypatch, "hidden-stale-public")
    ordinary = _load_settings(source, monkeypatch, "ordinary")

    assert public["PUBLIC_VALIDATION"] is True
    assert _augmentation_tuple(public) == (1, None, 8, 2, 2, 2, 1, 2, 2)
    assert public["EVAL_ONLY_KEYS"] == ["0934a4d8", "36a08778", "981571dc"]

    assert hidden["PUBLIC_VALIDATION"] is False
    assert _augmentation_tuple(hidden) == (4, None, 32, 2, None, 16, 1, None, 8)
    assert hidden["EVAL_ONLY_KEYS"] != ["stale-public"]
    assert ordinary["PUBLIC_VALIDATION"] is False
    assert _augmentation_tuple(ordinary) == _augmentation_tuple(hidden)


def test_fast_public_requires_the_public_panel(audited_notebooks):
    ensemble, reference = audited_notebooks
    with pytest.raises(ValueError, match="Fast public augmentations require"):
        repair.repair(ensemble, reference, public_eval=False, fast_public=True)


def _gate_values(notebook, settings, public):
    """Evaluate only the gate's two settings dictionaries with a fake CFG."""
    gate_source = next(
        repair.source(cell)
        for cell in notebook["cells"]
        if "expected_primary_settings = " in repair.source(cell)
    )
    tree = ast.parse(gate_source)
    cfg_values = {
        key: value
        for key, value in settings.items()
        if not key.startswith("__")
    }
    cfg = SimpleNamespace(**cfg_values)
    cfg.PUBLIC_VALIDATION = public
    execution = {"CFG": cfg}
    for node in tree.body:
        is_target_assignment = isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in {"resolved_primary_settings", "expected_primary_settings"}
            for target in node.targets
        )
        updates_expected = isinstance(node, ast.If) and any(
            isinstance(child, ast.Name) and child.id == "expected_primary_settings"
            for child in ast.walk(node)
        )
        if is_target_assignment or updates_expected:
            module = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(module)
            exec(compile(module, "settings-gate", "exec"), execution)
    return execution["resolved_primary_settings"], execution["expected_primary_settings"]


@pytest.mark.parametrize("mode,public", [("public", True), ("hidden-stale-public", False), ("ordinary", False)])
def test_notebook_gate_matches_fast_public_runtime(fast_public_notebook, monkeypatch, mode, public):
    settings = _load_settings(_settings_source(fast_public_notebook), monkeypatch, mode)
    resolved, expected = _gate_values(fast_public_notebook, settings, public)
    assert resolved == expected
    if public:
        assert expected["TRAIN_AUG_COUNT"] == 8
        assert expected["INFERENCE_AUG_COUNT"] == 2
        assert expected["RESCORE_AUG_COUNT"] == 2
    else:
        assert expected["TRAIN_AUG_COUNT"] == 32
        assert expected["INFERENCE_AUG_COUNT"] == 16
        assert expected["RESCORE_AUG_COUNT"] == 8


def test_public_plan_records_reduced_counts(fast_public_notebook):
    acceptance_sources = [
        repair.source(cell)
        for cell in fast_public_notebook["cells"]
        if "nvarc_augmentations" in repair.source(cell)
    ]
    assert acceptance_sources
    assert "'train_examples': 8" in "\n".join(acceptance_sources)
    assert "'inference_views': 2" in "\n".join(acceptance_sources)
    assert "'rescore_views': 2" in "\n".join(acceptance_sources)


def test_fast_public_metadata_is_explicit(fast_public_notebook):
    metadata = fast_public_notebook["metadata"]["arcsmith_runtime_repair"]
    assert metadata["public_evaluation_acceptance"] is True
    assert metadata["fast_public_augmentations"] is True
    assert metadata["isolated_vllm_environment"] is True
