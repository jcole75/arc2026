from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import patch_nvarc_ensemble_multitest_first_kernel as builder  # noqa: E402


def source(notebook: dict, index: int) -> str:
    return "".join(notebook["cells"][index].get("source", []))


@pytest.mark.skipif(not builder.SOURCE.is_file(), reason="pulled Kaggle kernel is missing")
def test_kernel_uses_multi_test_first_not_visible_sjf():
    notebook = builder.patch(json.loads(builder.SOURCE.read_text()))
    cfg = source(notebook, 13)
    jobs = source(notebook, 15)
    embedded = source(notebook, 14)
    runtime = source(notebook, 17)
    intro = source(notebook, 10)

    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "multi-test-first"' in cfg
    assert 'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"' not in cfg
    assert "-len(challenges.get(str(job[\"task_id\"]), {}).get(\"test\") or [])" in jobs
    assert 'if policy == "multi-test-first":' in embedded
    assert 'str(getattr(CFG, "ENSEMBLE_OPENCODE_JOB_ORDER", "challenge"))' in runtime
    assert "most-test-pairs-first" in intro
    assert "8f5cfda6f1ba2b64bc32aea3a5f2431c65eff126d288a7128951543cf123a16e" in source(notebook, 11)
    assert "8f5cfda6f1ba2b64bc32aea3a5f2431c65eff126d288a7128951543cf123a16e" in source(notebook, 14)
    assert "13770c362cd0fb78fb574a5bfe05dca5132d3718ec46a7af9344bdc2fe965186" not in source(notebook, 11)
    assert "13770c362cd0fb78fb574a5bfe05dca5132d3718ec46a7af9344bdc2fe965186" not in source(notebook, 14)
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        text = source(notebook, index)
        if text.startswith("%%writefile "):
            text = text.split("\n", 1)[1]
        ast.parse(text, filename=f"cell-{index}")
