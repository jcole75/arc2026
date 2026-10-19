"""Bind the successor notebook to v17 with only the intended routing edit."""
from __future__ import annotations

import ast
import copy
import hashlib
import json

from scripts.build_arcsmith_scored_holes_validation_20260928 import (
    BASE, BASE_SHA256, HELPER, HELPER_RELATIVE, OUTPUT, build, source,
)


def test_successor_changes_only_helper_manifest_and_public_acceptance():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest() == BASE_SHA256
    base = json.loads(BASE.read_text())
    candidate = build()
    saved = json.loads(OUTPUT.read_text())
    assert candidate == saved
    changed = [i for i, (old, new) in enumerate(zip(base["cells"], candidate["cells"]))
               if old != new]
    assert changed == [1, 8, 36]
    assert len(base["cells"]) == len(candidate["cells"])
    assert all(old == new for i, (old, new) in enumerate(zip(base["cells"], candidate["cells"]))
               if i not in changed)

    embedded = source(candidate["cells"][36]).split("\n", 1)[1]
    assert embedded == HELPER.read_text()
    manifest = candidate["metadata"]["arc2026_readable_source"]["inline_source_files"]
    assert manifest[HELPER_RELATIVE] == hashlib.sha256(HELPER.read_bytes()).hexdigest()
    assert len(manifest) == 22
    assert candidate["metadata"]["arcsmith_kgmon_targeting"]["fraction"] == 0.25


def test_public_acceptance_requires_an_actual_scored_hole():
    acceptance = source(build()["cells"][1])
    tree = ast.parse(acceptance)
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "finish_inline_acceptance")
    assert "hidden_rerun() or not info.get('enabled')" in ast.unparse(fn.body[0].test)
    assert "'real_scored_hole_selected': bool(scored_holes)" in acceptance
    assert "if row.get('admission_mode') == 'existing_hole_priority'" in acceptance
    assert "'real_scored_hole_queries': scored_holes" in acceptance


def test_quick_save_payload_stays_below_kaggle_limit():
    payload = copy.deepcopy(build())
    for cell in payload["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        if isinstance(cell["source"], list):
            cell["source"] = "".join(cell["source"])
    assert len(json.dumps(payload).encode()) < 1_048_576
