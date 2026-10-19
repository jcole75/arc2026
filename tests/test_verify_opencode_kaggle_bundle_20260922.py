"""Check drift between executed notebook files and its runtime receipt gate."""

import hashlib
import importlib.util
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts/verify_opencode_kaggle_bundle_20260922.py"
SPEC = importlib.util.spec_from_file_location("packed_verify", PATH)
VERIFY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def notebook(body="answer = 1\n"):
    sha = hashlib.sha256(body.encode()).hexdigest()
    return {"cells": [
        {"cell_type": "code", "source": ["%%writefile settings.py\n", body]},
        {"cell_type": "code", "source": [
            f"if enabled:\n    expected_runtime_hashes = {{'settings.py': [{sha!r}]}}\n"]},
    ]}


def test_written_runtime_contract_matches_exact_cell_bytes():
    rows = VERIFY.verify_written_runtime(notebook())
    assert len(rows) == 1 and rows[0]["accepted"]


def test_changed_written_runtime_cannot_pass_stale_receipt():
    value = notebook()
    value["cells"][0]["source"][-1] = "answer = 2\n"
    with pytest.raises(ValueError, match="hash rejected"):
        VERIFY.verify_written_runtime(value)


def test_missing_or_duplicate_runtime_cells_fail_closed():
    value = notebook()
    value["cells"].pop(0)
    with pytest.raises(ValueError, match="no writefile"):
        VERIFY.verify_written_runtime(value)
    value = notebook()
    value["cells"].insert(0, value["cells"][0])
    with pytest.raises(ValueError, match="duplicate runtime"):
        VERIFY.verify_written_runtime(value)
