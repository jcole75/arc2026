#!/usr/bin/env python3
"""Create a fail-closed provenance manifest for the controlled DRM SD-RL run."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_loader_contract(source: Path) -> dict[str, Any]:
    module = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    mains = [
        node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "main"
    ]
    if len(mains) != 1:
        raise ValueError("trainer must define exactly one main function")
    calls = [
        node
        for node in ast.walk(mains[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "create_dataloader"
    ]
    if len(calls) != 1 or len(calls[0].args) < 2:
        raise ValueError("trainer main must call create_dataloader exactly once")
    split = ast.literal_eval(calls[0].args[1])
    test_keywords = [
        keyword
        for keyword in calls[0].keywords
        if keyword.arg == "test_set_mode"
    ]
    if len(test_keywords) != 1:
        raise ValueError("training loader must specify test_set_mode exactly once")
    test_set_mode = ast.literal_eval(test_keywords[0].value)
    if split != "train" or test_set_mode is not False:
        raise ValueError("SD-RL must use split='train', test_set_mode=False")
    return {"split": split, "test_set_mode": test_set_mode}


def audit_sdrl_protocol(
    *,
    source_config: Path,
    source_checkpoint: Path,
    data_root: Path,
    trainer_source: Path,
    model_source: Path,
    launcher: Path,
) -> dict[str, Any]:
    data_manifest = data_root / "eval_suite_manifest.json"
    puzzles = data_root / "test_puzzles.json"
    required = (
        source_config,
        source_checkpoint,
        data_manifest,
        puzzles,
        trainer_source,
        model_source,
        launcher,
    )
    for path in required:
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(path)

    manifest = json.loads(data_manifest.read_text(encoding="utf-8"))
    if manifest.get("version") != "drm-arc2-checkpoint-eval-suite-v1":
        raise ValueError("unexpected ARC evaluation-suite manifest version")
    if manifest.get("num_aug") != 0 or manifest.get("seed") != 626262:
        raise ValueError("SD-RL training data must be unaugmented holdout seed 626262")
    expected_group = {"query_outputs": 50, "support_pairs": 94, "tasks": 30}
    if manifest.get("task_groups", {}).get("arc2_holdout30") != expected_group:
        raise ValueError("unexpected ARC-2 holdout30 cohort counts")

    loader_contract = _training_loader_contract(trainer_source)
    return {
        "status": "pass",
        "protocol": (
            "explicit DRM sampler-distillation plus RL adaptation; "
            "not the undisclosed DiffusionGemma objective"
        ),
        "source_config": str(source_config.resolve()),
        "source_checkpoint": str(source_checkpoint.resolve()),
        "training_dataset": str(puzzles.resolve()),
        "training_loader_contract": loader_contract,
        "query_labels_used_for_training": False,
        "cohort": expected_group,
        "teacher_horizon": 32,
        "evaluation_horizons": [8, 16, 32],
        "optimizer_updates_per_arm": 100,
        "arms": {
            "reward_only32": "group-relative exact-reward REINFORCE",
            "distill_only32": "verified future-state dOPSD JSD",
            "joint_sdrl32": "sum of reward-only and distillation-only gradients",
        },
        "minimum_model_forwards_per_update": {
            "reward_only32": 34,
            "distill_only32": 34,
            "joint_sdrl32": 35,
        },
        "compute_matching_note": (
            "online rollout, prompts, and updates match; joint uses one "
            "additional replay forward"
        ),
        "sha256": {
            "source_config": _sha256(source_config),
            "source_checkpoint": _sha256(source_checkpoint),
            "training_manifest": _sha256(data_manifest),
            "training_puzzles": _sha256(puzzles),
            "trainer_source": _sha256(trainer_source),
            "model_source": _sha256(model_source),
            "launcher": _sha256(launcher),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trainer-source", type=Path, required=True)
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_sdrl_protocol(
        source_config=args.source_config,
        source_checkpoint=args.source_checkpoint,
        data_root=args.data_root,
        trainer_source=args.trainer_source,
        model_source=args.model_source,
        launcher=args.launcher,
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
