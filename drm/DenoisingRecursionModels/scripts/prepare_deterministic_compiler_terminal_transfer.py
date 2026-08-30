#!/usr/bin/env python3
"""Validate and fingerprint the registered compiler-localized terminal stage."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import torch


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parents[1]
RECOVERY_ROOT = (
    MODEL_ROOT / "results" / "deterministic_support_program_compiler_20260810_v2"
)
ROLE_ROOT = MODEL_ROOT / "results" / "support_role_binder_20260810_v1"
SYNTHETIC_ROOT = MODEL_ROOT / "results" / "factorized_typed_workspace_20260810_v1"
TRAIN_DATA = MODEL_ROOT / "data" / "deterministic_compiler_train28_aug4"
VALIDATION_DATA = MODEL_ROOT / "data" / "deterministic_compiler_validation16_aug4"
SOURCE_CHECKPOINT = (
    MODEL_ROOT
    / "results"
    / "active_token_router_local_20260809_v2"
    / "pilot"
    / "seed42"
    / "active_token"
    / "step_250"
)
PROTOCOL = REPO_ROOT / "drm" / "experiments_to_do" / "deterministic_compiler_localized_terminal_program.md"
ARMS = {
    "dense": "dense",
    "position_scrambled": "position_scrambled",
    "support_scrambled": "support_scrambled",
    "candidate": "compiled",
}
TRAINING_SEEDS = {52: 10152, 53: 10153, 54: 10154}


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
        raise SystemExit("compiler terminal transfer requires --authorized")
    if args.smoke and not 1 <= args.steps <= 5:
        raise SystemExit("registered terminal smoke is limited to five steps")
    if not args.smoke and args.steps != 100:
        raise SystemExit("full compiler terminal run requires exactly 100 steps")

    recovery_manifest_path = RECOVERY_ROOT / "manifest.json"
    recovery_summary_path = RECOVERY_ROOT / "summary.json"
    synthetic = {
        seed: SYNTHETIC_ROOT / f"seed{seed}" / "workspace.pt"
        for seed in TRAINING_SEEDS
    }
    binders = {
        seed: ROLE_ROOT / f"seed{seed}" / "binder.pt" for seed in TRAINING_SEEDS
    }
    source_files = (
        Path(__file__).resolve(),
        MODEL_ROOT / "scripts" / "run_deterministic_compiler_terminal_transfer.py",
        MODEL_ROOT / "dataset" / "build_deterministic_compiler_terminal_cohorts.py",
        MODEL_ROOT / "models" / "support_role_terminal_prior.py",
        MODEL_ROOT / "models" / "support_role_binder.py",
        MODEL_ROOT / "models" / "recursive_reasoning" / "rm.py",
        MODEL_ROOT / "models" / "losses.py",
        MODEL_ROOT / "pretrain.py",
        MODEL_ROOT / "finetune_checkpoint.py",
        MODEL_ROOT / "evaluate_checkpoint.py",
        MODEL_ROOT / "configs" / "cfg_local_arc1_compiler_terminal_eval.yaml",
        MODEL_ROOT / "configs" / "cfg_local_arc1_compiler_terminal_halt_eval.yaml",
        MODEL_ROOT / "tests" / "test_support_role_terminal_prior.py",
        PROTOCOL,
    )
    required = (
        recovery_manifest_path,
        recovery_summary_path,
        TRAIN_DATA,
        VALIDATION_DATA,
        SOURCE_CHECKPOINT,
        *synthetic.values(),
        *binders.values(),
        *source_files,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"missing compiler-terminal input: {missing}")
    recovery_summary = json.loads(recovery_summary_path.read_text(encoding="utf-8"))
    gate = recovery_summary["program_gate"]
    if not gate["passed"] or gate["passing_cores"] != 3:
        raise SystemExit("clean compiler recovery did not pass all three registered cores")
    recovery_manifest = json.loads(recovery_manifest_path.read_text(encoding="utf-8"))
    expected_train = sorted(
        item["task_id"]
        for item in recovery_manifest["eligible_tasks"]
        if item["split"] == "train"
    )
    expected_validation = sorted(
        item["task_id"]
        for item in recovery_manifest["eligible_tasks"]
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
        raise SystemExit("materialized cohorts differ from the recovery manifest")
    if len(train_ids) != 28 or len(validation_ids) != 16:
        raise SystemExit("materialized cohorts differ from registered task counts")
    overlap = sorted(set(train_ids) & set(validation_ids))
    train_families = set(train_manifest["task_families"].values())
    validation_families = set(validation_manifest["task_families"].values())
    family_overlap = sorted(train_families & validation_families)
    if overlap or family_overlap or len(train_families) != 6 or len(validation_families) != 3:
        raise SystemExit(
            f"registered split invariant failed: task={overlap}, family={family_overlap}"
        )
    train_tree, train_files = tree_sha256(TRAIN_DATA)
    validation_tree, validation_files = tree_sha256(VALIDATION_DATA)
    manifest = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "conditional compiler terminal branch authorized by user Go",
        "steps": args.steps,
        "smoke": args.smoke,
        "device": "cuda",
        "global_batch_size": 8,
        "optimizer": "Adam-atan2",
        "learning_rate": 0.0003,
        "ema_rate": 0.90,
        "synthetic_seeds": list(TRAINING_SEEDS),
        "training_seeds": {str(key): value for key, value in TRAINING_SEEDS.items()},
        "evaluation_seed": 10242,
        "trainable_parameter_substring": "support_role_terminal_gain",
        "arms": {"zero": "unmodified all-HALT source", **ARMS},
        "gate": {
            "candidate_must_weakly_dominate": [
                "zero",
                "dense",
                "position_scrambled",
                "support_scrambled",
            ],
            "required_passing_seeds": 2,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "source_checkpoint": {
            "path": str(SOURCE_CHECKPOINT.resolve()),
            "bytes": SOURCE_CHECKPOINT.stat().st_size,
            "sha256": sha256(SOURCE_CHECKPOINT),
        },
        "recovery_manifest": {
            "path": str(recovery_manifest_path.resolve()),
            "sha256": sha256(recovery_manifest_path),
        },
        "recovery_summary": {
            "path": str(recovery_summary_path.resolve()),
            "sha256": sha256(recovery_summary_path),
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
    if not manifest["environment"]["cuda_available"]:
        raise SystemExit("registered compiler terminal run requires local CUDA")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old.pop("created_at_utc", None)
        comparable = dict(manifest)
        comparable.pop("created_at_utc", None)
        if old != comparable:
            raise SystemExit(f"compiler terminal manifest mismatch: {path}")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(path),
                "train_tasks": len(train_ids),
                "validation_tasks": len(validation_ids),
                "train_families": len(train_families),
                "validation_families": len(validation_families),
                "cuda": manifest["environment"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
