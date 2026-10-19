"""Regression checks for the Kaggle quick-save payload compaction.

Kaggle rejects a notebook whose serialized quick-save request is at least one
MiB.  The candidate builder may compact only the large embedded evaluator;
these checks keep that size fix provenance-safe by comparing the embedded
module's AST and string literals with immutable v13.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "work"
    / "arcsmith_score625_audit_20260925"
    / "inference_repl_repair_20260926"
    / "uploaded_source.ipynb"
)
LIMIT_BYTES = 1_048_576
LARGE_MODULE_SUFFIX = "scripts/eval_opencode_precommit_reconcile_arc2.py"
UNCHANGED_NVARC_FILES = (
    "runtime_compat.py",
    "settings.py",
    "arc_loader.py",
    "arc_decoder.py",
    "arc_solver.py",
    "starter.py",
    "make_submission.py",
    "run_all.py",
)


@pytest.fixture(scope="module")
def builder_and_notebooks():
    """Build the current candidate from immutable v13 without uploading it."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import create_arcsmith_kgmon_targeting_20260927 as builder
    from repair_arcsmith_nvarc_runtime_20260925 import writefiles

    base = json.loads(BASE.read_text(encoding="utf-8"))
    candidate = builder.build()
    return builder, writefiles(base), writefiles(candidate)


def _suffix_file(files, suffix):
    matches = [(name, value) for name, value in files.items() if name.endswith(suffix)]
    assert len(matches) == 1, f"expected one embedded {suffix}, got {len(matches)}"
    return matches[0][1]


def _ast_dump(text):
    return ast.dump(ast.parse(text), include_attributes=False)


def _string_constants(text):
    return [
        node.value
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _quick_save_payload(notebook):
    """Apply the exact normalization performed before ApiSaveKernelRequest."""
    payload = copy.deepcopy(notebook)
    for cell in payload["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        if isinstance(cell["source"], list):
            cell["source"] = "".join(cell["source"])
    return payload


def test_generated_quick_save_payload_is_strictly_under_kaggle_limit(
    builder_and_notebooks,
):
    builder, _base_files, _candidate_files = builder_and_notebooks
    # quick_save() loads the notebook and calls json.dumps(payload) with the
    # default separators, so measure that exact request representation.
    payload = _quick_save_payload(builder.build())
    serialized = json.dumps(payload).encode("utf-8")
    assert len(serialized) < LIMIT_BYTES


def test_large_embedded_module_ast_matches_immutable_v13(builder_and_notebooks):
    _builder, base_files, candidate_files = builder_and_notebooks
    base = _suffix_file(base_files, LARGE_MODULE_SUFFIX)
    candidate = _suffix_file(candidate_files, LARGE_MODULE_SUFFIX)
    assert _ast_dump(candidate) == _ast_dump(base)


def test_large_embedded_module_string_constants_are_unchanged(builder_and_notebooks):
    _builder, base_files, candidate_files = builder_and_notebooks
    base = _suffix_file(base_files, LARGE_MODULE_SUFFIX)
    candidate = _suffix_file(candidate_files, LARGE_MODULE_SUFFIX)
    assert _string_constants(candidate) == _string_constants(base)


@pytest.mark.parametrize("relative", UNCHANGED_NVARC_FILES)
def test_nvarc_sources_are_byte_identical_to_immutable_v13(
    builder_and_notebooks, relative,
):
    _builder, base_files, candidate_files = builder_and_notebooks
    assert candidate_files[relative] == base_files[relative]
