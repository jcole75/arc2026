#!/usr/bin/env python3
"""Apply label-safe visible-size SJF ordering to the frozen NVARC93k notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
EXPECTED_SOURCE_SHA256 = "e4e7917f16a2bc06aac803b55789dae25c75f37436b3f31bd87c8c7c964a9b19"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if sha256(NOTEBOOK) != EXPECTED_SOURCE_SHA256:
        raise SystemExit("notebook source hash drift")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = notebook["cells"][6]
    source = "".join(cell["source"])
    old = textwrap.dedent(
        '''\
        def keys_to_run():
            with open(CFG.challenges_path(), "r") as f:
                data = json.load(f)

            keys = sorted(data.keys())
            if not CFG.is_rerun() and CFG.EVAL_ONLY_KEYS is not None:
                allowed = set(CFG.EVAL_ONLY_KEYS)
                keys = [key for key in keys if key in allowed]
            return keys
        '''
    )
    new = textwrap.dedent(
        '''\
        def visible_task_cells(task):
            total = 0
            for pair in task.get("train", []):
                for field in ("input", "output"):
                    grid = pair.get(field, [])
                    total += sum(len(row) for row in grid)
            for query in task.get("test", []):
                grid = query.get("input", [])
                total += sum(len(row) for row in grid)
            return total


        def keys_to_run():
            with open(CFG.challenges_path(), "r") as f:
                data = json.load(f)

            # Label-safe shortest-job-first: use only training pairs and test inputs.
            keys = sorted(data.keys(), key=lambda key: (visible_task_cells(data[key]), key))
            if not CFG.is_rerun() and CFG.EVAL_ONLY_KEYS is not None:
                allowed = set(CFG.EVAL_ONLY_KEYS)
                keys = [key for key in keys if key in allowed]
            return keys
        '''
    )
    if old not in source:
        raise SystemExit("keys_to_run block drift")
    source = source.replace(old, new, 1)
    cell["source"] = source.splitlines(keepends=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
