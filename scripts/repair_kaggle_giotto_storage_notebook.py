"""Add the verified storage repair to an exact standalone Giotto notebook."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

try:
    from .kaggle_giotto_storage import patch_standalone_giotto_run_cell
    from .repair_kaggle_ensemble_storage_notebooks import executable_sha256
except ImportError:
    from kaggle_giotto_storage import patch_standalone_giotto_run_cell
    from repair_kaggle_ensemble_storage_notebooks import executable_sha256


def repair_notebook(notebook: dict) -> tuple[dict, dict]:
    repaired = copy.deepcopy(notebook)
    changed = []
    for index, cell in enumerate(repaired["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "from src import main" in source:
            cell["source"] = patch_standalone_giotto_run_cell(source).splitlines(keepends=True)
            changed.append(index)
        cell["outputs"] = []
        cell["execution_count"] = None
        compile("".join(cell["source"]), f"giotto-cell-{index}", "exec")
    if len(changed) != 1:
        raise ValueError("Expected exactly one standalone Giotto launch cell")
    return repaired, {
        "source_code_sha256": executable_sha256(notebook),
        "repaired_code_sha256": executable_sha256(repaired),
        "changed_cells": changed,
        "solver_recipe_changed": False,
        "competition_submitted": False,
        "policy": "cleanup_after_durable_prediction_and_training_child_exit",
    }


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
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
