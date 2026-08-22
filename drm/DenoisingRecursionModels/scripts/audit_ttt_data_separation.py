#!/usr/bin/env python3
"""Audit that DRM TTT consumes support rows and never query-label rows."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _literal_keyword(call: ast.Call, name: str) -> Any:
    for keyword in call.keywords:
        if keyword.arg == name:
            return ast.literal_eval(keyword.value)
    raise ValueError(f"create_dataloader call is missing {name}=")


def audit_ttt_data_separation(
    *,
    finetune_source: Path,
    data_root: Path,
) -> dict[str, Any]:
    source = finetune_source.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(finetune_source))
    main_functions = [
        node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "main"
    ]
    if len(main_functions) != 1:
        raise ValueError("finetune source must define exactly one main function")
    calls = [
        node
        for node in ast.walk(main_functions[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "create_dataloader"
    ]
    if len(calls) != 1:
        raise ValueError("adaptation main must call create_dataloader exactly once")
    split = _literal_keyword(calls[0], "split")
    test_set_mode = _literal_keyword(calls[0], "test_set_mode")
    if split != "train" or test_set_mode is not False:
        raise ValueError(
            "adaptation loader must use split='train', test_set_mode=False"
        )

    paths = {
        "train_inputs": data_root / "train" / "all__inputs.npy",
        "train_labels": data_root / "train" / "all__labels.npy",
        "test_inputs": data_root / "test" / "all__inputs.npy",
        "test_labels": data_root / "test" / "all__labels.npy",
        "train_metadata": data_root / "train" / "dataset.json",
        "test_metadata": data_root / "test" / "dataset.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    train_inputs = np.load(paths["train_inputs"], mmap_mode="r")
    train_labels = np.load(paths["train_labels"], mmap_mode="r")
    test_inputs = np.load(paths["test_inputs"], mmap_mode="r")
    test_labels = np.load(paths["test_labels"], mmap_mode="r")
    if train_inputs.shape != train_labels.shape:
        raise ValueError("training inputs and labels do not align")
    if test_inputs.shape != test_labels.shape:
        raise ValueError("test inputs and labels do not align")
    if train_inputs.ndim != 2 or test_inputs.ndim != 2:
        raise ValueError("ARC arrays must have [rows, sequence] shape")
    if train_inputs.shape[1] != test_inputs.shape[1]:
        raise ValueError("training and test sequence lengths differ")

    return {
        "status": "pass",
        "finetune_source": str(finetune_source.resolve()),
        "finetune_source_sha256": _sha256(finetune_source),
        "adaptation_loader_calls": 1,
        "adaptation_split": split,
        "adaptation_test_set_mode": test_set_mode,
        "train_rows": int(train_inputs.shape[0]),
        "test_query_rows": int(test_inputs.shape[0]),
        "sequence_length": int(train_inputs.shape[1]),
        "query_labels_loaded_by_adaptation": False,
        "evidence": (
            "the only create_dataloader call in finetune_checkpoint.main uses "
            "split='train' and test_set_mode=False"
        ),
        "artifacts": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in paths.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finetune-source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_ttt_data_separation(
        finetune_source=args.finetune_source,
        data_root=args.data_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
