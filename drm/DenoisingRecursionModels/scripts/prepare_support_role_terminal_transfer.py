#!/usr/bin/env python3
"""Validate and fingerprint the support-grounded terminal transfer stage."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
ROLE_ROOT = MODEL_ROOT / "results" / "support_role_binder_20260810_v1"
TRAIN_DATA = MODEL_ROOT / "data" / "support_role_family_train69_aug4"
VALIDATION_DATA = MODEL_ROOT / "data" / "support_role_family_validation37_aug4"
SOURCE_CHECKPOINT = (
    MODEL_ROOT
    / "results"
    / "active_token_router_local_20260809_v2"
    / "pilot"
    / "seed42"
    / "active_token"
    / "step_250"
)
PROTOCOL = (
    REPO_ROOT
    / "drm"
    / "experiments_to_do"
    / "support_grounded_terminal_transfer_program.md"
)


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        raise SystemExit("terminal transfer requires --authorized")
    if args.smoke and not 1 <= args.steps <= 5:
        raise SystemExit("registered terminal smoke is limited to five steps")
    if not args.smoke and args.steps != 100:
        raise SystemExit("full terminal run requires exactly 100 steps")

    role_manifest_path = ROLE_ROOT / "manifest.json"
    role_summary_path = ROLE_ROOT / "summary.json"
    synthetic = {
        seed: MODEL_ROOT
        / "results"
        / "factorized_typed_workspace_20260810_v1"
        / f"seed{seed}"
        / "workspace.pt"
        for seed in (52, 53, 54)
    }
    binders = {seed: ROLE_ROOT / f"seed{seed}" / "binder.pt" for seed in (52, 53, 54)}
    source_files = (
        Path(__file__).resolve(),
        MODEL_ROOT / "scripts" / "run_support_role_terminal_transfer.py",
        MODEL_ROOT / "dataset" / "build_support_role_terminal_cohorts.py",
        MODEL_ROOT / "models" / "support_role_terminal_prior.py",
        MODEL_ROOT / "models" / "support_role_binder.py",
        MODEL_ROOT / "models" / "recursive_reasoning" / "rm.py",
        MODEL_ROOT / "models" / "losses.py",
        MODEL_ROOT / "pretrain.py",
        MODEL_ROOT / "finetune_checkpoint.py",
        MODEL_ROOT / "evaluate_checkpoint.py",
        MODEL_ROOT / "configs" / "cfg_local_arc1_support_role_terminal_eval.yaml",
        MODEL_ROOT / "configs" / "cfg_local_arc1_support_role_halt_eval.yaml",
        PROTOCOL,
    )
    required = (
        role_manifest_path,
        role_summary_path,
        TRAIN_DATA,
        VALIDATION_DATA,
        SOURCE_CHECKPOINT,
        *synthetic.values(),
        *binders.values(),
        *source_files,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"missing terminal-transfer input: {missing}")
    role_summary = json.loads(role_summary_path.read_text(encoding="utf-8"))
    if not role_summary["program_gate"]["passed"]:
        raise SystemExit("role-recovery gate did not authorize terminal transfer")
    role_manifest = json.loads(role_manifest_path.read_text(encoding="utf-8"))
    expected_train = sorted(
        item["task_id"]
        for item in role_manifest["eligible_tasks"]
        if item["split"] == "train"
    )
    expected_validation = sorted(
        item["task_id"]
        for item in role_manifest["eligible_tasks"]
        if item["split"] == "validation"
    )
    train_manifest = json.loads(
        (TRAIN_DATA / "easy_suite_manifest.json").read_text(encoding="utf-8")
    )
    validation_manifest = json.loads(
        (VALIDATION_DATA / "easy_suite_manifest.json").read_text(encoding="utf-8")
    )
    train_ids = sorted(train_manifest["selected_task_ids"])
    validation_ids = sorted(validation_manifest["selected_task_ids"])
    if train_ids != expected_train or validation_ids != expected_validation:
        raise SystemExit("materialized terminal cohorts differ from role manifest")
    overlap = sorted(set(train_ids) & set(validation_ids))
    if overlap:
        raise SystemExit(f"terminal train/validation overlap: {overlap}")
    train_families = set(train_manifest["task_families"].values())
    validation_families = set(validation_manifest["task_families"].values())
    family_overlap = sorted(train_families & validation_families)
    if family_overlap:
        raise SystemExit(f"terminal family overlap: {family_overlap}")
    train_tree, train_files = tree_sha256(TRAIN_DATA)
    validation_tree, validation_files = tree_sha256(VALIDATION_DATA)
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "conditional terminal branch authorized by user Go",
        "steps": args.steps,
        "smoke": args.smoke,
        "global_batch_size": 8,
        "learning_rate": 0.0003,
        "ema_rate": 0.90,
        "synthetic_seeds": [52, 53, 54],
        "training_seeds": {"52": 8152, "53": 8153, "54": 8154},
        "evaluation_seed": 8242,
        "trainable_parameter_substring": "support_role_terminal_gain",
        "source_checkpoint": {
            "path": str(SOURCE_CHECKPOINT.resolve()),
            "bytes": SOURCE_CHECKPOINT.stat().st_size,
            "sha256": sha256(SOURCE_CHECKPOINT),
        },
        "role_manifest": {
            "path": str(role_manifest_path.resolve()),
            "sha256": sha256(role_manifest_path),
        },
        "role_summary": {
            "path": str(role_summary_path.resolve()),
            "sha256": sha256(role_summary_path),
        },
        "synthetic_checkpoints": {
            str(seed): {"path": str(path.resolve()), "sha256": sha256(path)}
            for seed, path in synthetic.items()
        },
        "binder_checkpoints": {
            str(seed): {"path": str(path.resolve()), "sha256": sha256(path)}
            for seed, path in binders.items()
        },
        "train_dataset": {
            "path": str(TRAIN_DATA.resolve()),
            "task_ids": train_ids,
            "families": sorted(train_families),
            "tree_sha256": train_tree,
            "files": train_files,
        },
        "validation_dataset": {
            "path": str(VALIDATION_DATA.resolve()),
            "task_ids": validation_ids,
            "families": sorted(validation_families),
            "tree_sha256": validation_tree,
            "files": validation_files,
        },
        "task_overlap": overlap,
        "family_overlap": family_overlap,
        "source_sha256": {
            str(path.relative_to(REPO_ROOT)): sha256(path) for path in source_files
        },
    }
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old.pop("created_at_utc", None)
        comparable = dict(manifest)
        comparable.pop("created_at_utc", None)
        if old != comparable:
            raise SystemExit(f"terminal manifest mismatch: {path}")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(path),
                "train_tasks": len(train_ids),
                "validation_tasks": len(validation_ids),
                "task_overlap": overlap,
                "family_overlap": family_overlap,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
