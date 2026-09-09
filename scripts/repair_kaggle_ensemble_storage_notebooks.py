"""Apply the storage repair to an exact saved ensemble notebook.

This preserves the published solver recipes instead of regenerating historical
versions from a builder whose defaults may have changed since deployment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


try:
    from .kaggle_ensemble_storage import audit_nvarc_storage_policy, patch_drm_cell
    from .kaggle_giotto_storage import patch_giotto_setup_cell
except ImportError:
    from kaggle_ensemble_storage import audit_nvarc_storage_policy, patch_drm_cell
    from kaggle_giotto_storage import patch_giotto_setup_cell


def executable_sha256(notebook: dict) -> str:
    source = "\n\n".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    return hashlib.sha256(source.encode()).hexdigest()


def repair_notebook(notebook: dict) -> tuple[dict, dict]:
    repaired = copy.deepcopy(notebook)
    primary_audit = audit_nvarc_storage_policy(notebook)
    changed_cells = []
    changed_giotto_cells = []
    for index, cell in enumerate(repaired["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "def ensemble_drm_main() -> int:" in source:
            cell["source"] = patch_drm_cell(source).splitlines(keepends=True)
            changed_cells.append(index)
        if "SECONDARY_RUNTIME_READY = True" in source and "Giotto" in source:
            cell["source"] = patch_giotto_setup_cell(source).splitlines(keepends=True)
            changed_giotto_cells.append(index)
        cell["outputs"] = []
        cell["execution_count"] = None
        code = "".join(cell["source"])
        if code.startswith("%%writefile "):
            code = code.split("\n", 1)[1]
        compile(code, f"ensemble-cell-{index}", "exec")
    if len(changed_cells) != 1:
        raise ValueError("Expected exactly one progressive DRM runtime cell")
    if audit_nvarc_storage_policy(repaired) != primary_audit:
        raise ValueError("Storage repair changed the NVARC primary")
    receipt = {
        "source_code_sha256": executable_sha256(notebook),
        "repaired_code_sha256": executable_sha256(repaired),
        "changed_drm_cells": changed_cells,
        "changed_giotto_cells": changed_giotto_cells,
        "nvarc_storage_audit": primary_audit,
        "solver_recipe_changed": False,
        "competition_submitted": False,
    }
    return repaired, receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    notebook, receipt = repair_notebook(json.loads(args.source.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=1) + "\n")
    receipt_path = args.output.with_suffix(".storage-receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(args.output)
    print(receipt_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
