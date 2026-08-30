#!/usr/bin/env python3
"""Validate and fingerprint the registered factorized ARC alignment stage."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path) -> tuple[str, list[dict[str, Any]]]:
    digest = hashlib.sha256()
    files = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        file_hash = sha256(path)
        size = path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        files.append({"path": relative, "bytes": size, "sha256": file_hash})
    return digest.hexdigest(), files


def manifest_ids(dataset: Path) -> list[str]:
    path = dataset / "easy_suite_manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["selected_task_ids"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("factorized ARC alignment requires --authorized")
    if args.steps <= 0:
        raise SystemExit("steps must be positive")
    alignment_data = MODEL_ROOT / "data" / "arc1_easy_disjoint20_aug4"
    evaluation_data = MODEL_ROOT / "data" / "arc1_smallest20_aug4"
    source_checkpoint = (
        MODEL_ROOT
        / "results"
        / "active_token_router_local_20260809_v2"
        / "pilot"
        / "seed42"
        / "active_token"
        / "step_250"
    )
    synthetic = {
        seed: MODEL_ROOT
        / "results"
        / "factorized_typed_workspace_20260810_v1"
        / f"seed{seed}"
        / "workspace.pt"
        for seed in (52, 53, 54)
    }
    protocol = (
        REPO_ROOT
        / "drm"
        / "experiments_to_do"
        / "factorized_arc_alignment_program.md"
    )
    source_files = (
        Path(__file__).resolve(),
        MODEL_ROOT / "models" / "aligned_factorized_workspace.py",
        MODEL_ROOT / "models" / "factorized_typed_workspace.py",
        MODEL_ROOT / "models" / "routed_loop_controller.py",
        MODEL_ROOT / "models" / "recursive_reasoning" / "rm.py",
        MODEL_ROOT / "pretrain.py",
        MODEL_ROOT / "finetune_checkpoint.py",
        MODEL_ROOT / "evaluate_checkpoint.py",
        MODEL_ROOT / "configs" / "cfg_local_arc1_factorized_alignment_eval.yaml",
        protocol,
    )
    required = (
        alignment_data,
        evaluation_data,
        source_checkpoint,
        *synthetic.values(),
        *source_files,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"missing alignment input: {missing}")
    alignment_ids = manifest_ids(alignment_data)
    evaluation_ids = manifest_ids(evaluation_data)
    overlap = sorted(set(alignment_ids) & set(evaluation_ids))
    if overlap:
        raise SystemExit(f"alignment/evaluation task overlap: {overlap}")
    alignment_tree, alignment_files = tree_sha256(alignment_data)
    evaluation_tree, evaluation_files = tree_sha256(evaluation_data)
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "conditional ARC branch authorized by user Go",
        "steps": args.steps,
        "global_batch_size": 8,
        "learning_rate": 0.0003,
        "ema_rate": 0.99,
        "synthetic_seeds": [52, 53, 54],
        "adapter_training_seeds": [6052, 6053, 6054],
        "evaluation_seed": 4242,
        "trainable_parameter_substring": "alignment_",
        "source_checkpoint": {
            "path": str(source_checkpoint.resolve()),
            "bytes": source_checkpoint.stat().st_size,
            "sha256": sha256(source_checkpoint),
        },
        "synthetic_checkpoints": {
            str(seed): {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for seed, path in synthetic.items()
        },
        "alignment_dataset": {
            "path": str(alignment_data.resolve()),
            "task_ids": alignment_ids,
            "tree_sha256": alignment_tree,
            "files": alignment_files,
        },
        "evaluation_dataset": {
            "path": str(evaluation_data.resolve()),
            "task_ids": evaluation_ids,
            "tree_sha256": evaluation_tree,
            "files": evaluation_files,
        },
        "task_id_overlap": overlap,
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256(path) for path in source_files
        },
    }
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        comparable_old = {
            key: value for key, value in old.items() if key != "created_at_utc"
        }
        comparable_new = {
            key: value for key, value in manifest.items() if key != "created_at_utc"
        }
        if comparable_old != comparable_new:
            raise SystemExit(f"alignment manifest mismatch: {path}")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(path),
                "alignment_tasks": len(alignment_ids),
                "evaluation_tasks": len(evaluation_ids),
                "overlap": overlap,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
