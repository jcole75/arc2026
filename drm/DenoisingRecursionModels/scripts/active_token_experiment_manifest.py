#!/usr/bin/env python3
"""Validate and fingerprint the local active-token DRM experiment.

This script performs no model forward pass, training, or evaluation.  It
validates the source checkpoint/config, the query-blind ARC cohort, and the
three matched Hydra arms, then writes an immutable preflight manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch


ARMS = {
    "dense": "cfg_local_arc1_smallest20_support_w256_dense_eval",
    "option_loop": "cfg_local_arc1_smallest20_support_w256_option_critic_eval",
    "active_token": (
        "cfg_local_arc1_smallest20_support_w256_active_token_router_eval"
    ),
}

CODE_PATHS = (
    "models/active_token_workspace.py",
    "models/routed_loop_controller.py",
    "models/recursive_reasoning/rm.py",
    "models/losses.py",
    "pretrain.py",
    "finetune_checkpoint.py",
    "evaluate_checkpoint.py",
    "puzzle_dataset.py",
    "dataset/build_arc1_easy_eval_suite.py",
    "scripts/run_active_token_router_local.ps1",
    "scripts/active_token_experiment_manifest.py",
    "scripts/summarize_active_token_experiment.py",
    "tests/test_active_token_workspace.py",
    "tests/test_active_token_experiment_manifest.py",
    "tests/test_summarize_active_token_experiment.py",
    "tests/test_routed_loop_controller.py",
    "tests/test_routed_loop_controller_integration.py",
)

PROTOCOL_PATHS = (
    "../experiments_to_do/active_token_recurrent_router_program.md",
    "../../docs/papers/active_token_recurrent_router_arc.md",
)


def _parse_args() -> argparse.Namespace:
    model_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=model_root)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke-steps", type=int, default=5)
    parser.add_argument("--pilot-steps", type=int, default=250)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: Path) -> tuple[str, list[dict[str, Any]]]:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    entries: list[dict[str, Any]] = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        file_digest = sha256_file(path)
        size = path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\0")
        entries.append(
            {"path": relative, "sha256": file_digest, "bytes": size}
        )
    return digest.hexdigest(), entries


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compose_configs(model_root: Path) -> dict[str, dict[str, Any]]:
    config_dir = model_root / "configs"
    configs: dict[str, dict[str, Any]] = {}
    for arm, name in ARMS.items():
        with initialize_config_dir(
            config_dir=str(config_dir),
            version_base=None,
        ):
            config = compose(config_name=name)
        configs[arm] = OmegaConf.to_container(config, resolve=True)  # type: ignore[assignment]
    return configs


def _assert_matched_configs(configs: dict[str, dict[str, Any]]) -> None:
    dense_non_arch = {
        key: value
        for key, value in configs["dense"].items()
        if key != "arch"
    }
    for arm in ("option_loop", "active_token"):
        candidate = {
            key: value
            for key, value in configs[arm].items()
            if key != "arch"
        }
        if candidate != dense_non_arch:
            raise ValueError(f"{arm} non-architecture config is not matched")

    dense_arch = configs["dense"]["arch"]
    for arm in ("option_loop", "active_token"):
        candidate_arch = configs[arm]["arch"]
        shared = {
            key: value
            for key, value in candidate_arch.items()
            if not key.startswith("routed_loop_controller_")
        }
        if shared != dense_arch:
            raise ValueError(
                f"{arm} changes base architecture outside controller fields"
            )

    option_arch = configs["option_loop"]["arch"]
    active_arch = configs["active_token"]["arch"]
    for key, value in option_arch.items():
        if key.startswith("routed_loop_controller_active_token_"):
            continue
        if active_arch.get(key) != value:
            raise ValueError(
                "active-token arm differs from OptionLoop outside active-token "
                f"fields: {key}"
            )


def _assert_source_compatible(
    source_checkpoint: Path,
    dense_arch: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    source_config_path = source_checkpoint.parent / "all_config.yaml"
    if not source_config_path.is_file():
        raise FileNotFoundError(
            f"source all_config.yaml is missing: {source_config_path}"
        )
    source_config = OmegaConf.to_container(
        OmegaConf.load(source_config_path),
        resolve=True,
    )
    source_arch = source_config["arch"]
    mismatches = {
        key: {"source": value, "target": dense_arch.get(key)}
        for key, value in source_arch.items()
        if key in dense_arch and dense_arch[key] != value
    }
    if mismatches:
        raise ValueError(
            "source and dense target architectures differ: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return source_config_path, source_config


def _validate_dataset(data_path: Path) -> dict[str, Any]:
    manifest_path = data_path / "easy_suite_manifest.json"
    train_metadata_path = data_path / "train" / "dataset.json"
    test_metadata_path = data_path / "test" / "dataset.json"
    for path in (manifest_path, train_metadata_path, test_metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"required dataset metadata missing: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train = json.loads(train_metadata_path.read_text(encoding="utf-8"))
    test = json.loads(test_metadata_path.read_text(encoding="utf-8"))
    task_count = int(manifest["task_count"])
    if manifest.get("selection_is_query_solution_blind") is not True:
        raise ValueError("ARC cohort selection is not query-solution-blind")
    if manifest.get("sources", {}).get("solutions", {}).get(
        "used_for_selection"
    ) is not False:
        raise ValueError("ARC solutions were not explicitly excluded from selection")
    if train.get("total_groups") != task_count:
        raise ValueError("train split task count does not match the cohort manifest")
    if test.get("total_groups") != task_count:
        raise ValueError("test split task count does not match the cohort manifest")
    support_pairs = int(manifest["support_pairs"])
    train_examples = round(
        float(train["mean_puzzle_examples"]) * int(train["total_groups"])
    )
    if train_examples != support_pairs:
        raise ValueError("train split is not the registered demonstration set")
    query_outputs = int(manifest["query_outputs"])
    test_examples = round(
        float(test["mean_puzzle_examples"]) * int(test["total_groups"])
    )
    if test_examples != query_outputs:
        raise ValueError("test split is not the registered query set")
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "selection_is_query_solution_blind": True,
        "task_count": task_count,
        "support_pairs": support_pairs,
        "query_outputs": query_outputs,
        "selected_task_ids": manifest["selected_task_ids"],
        "source_challenges_sha256": manifest["sources"]["challenges"]["sha256"],
        "source_solutions_sha256": manifest["sources"]["solutions"]["sha256"],
    }


def _git_metadata(repo_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ("git", *args),
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "branch": run("branch", "--show-current"),
            "status_short": run("status", "--short").splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": str(exc)}


def _device_metadata() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("the registered local experiment requires CUDA")
    properties = torch.cuda.get_device_properties(0)
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_index": 0,
        "device_name": properties.name,
        "total_memory_bytes": properties.total_memory,
    }


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    model_root = args.model_root.resolve()
    repo_root = model_root.parents[1]
    source_checkpoint = args.source_checkpoint.resolve()
    data_path = args.data_path.resolve()
    if not source_checkpoint.is_file():
        raise FileNotFoundError(f"source checkpoint is missing: {source_checkpoint}")
    if not data_path.is_dir():
        raise FileNotFoundError(f"dataset is missing: {data_path}")
    if min(args.batch_size, args.smoke_steps, args.pilot_steps) <= 0:
        raise ValueError("batch size and step budgets must be positive")

    configs = _compose_configs(model_root)
    _assert_matched_configs(configs)
    source_config_path, _ = _assert_source_compatible(
        source_checkpoint,
        configs["dense"]["arch"],
    )
    data_metadata = _validate_dataset(data_path)
    data_tree_sha256, data_files = sha256_tree(data_path)

    code_entries = []
    for relative in CODE_PATHS:
        path = model_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"registered code file missing: {path}")
        code_entries.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    protocol_entries = []
    for relative in PROTOCOL_PATHS:
        path = (model_root / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"registered protocol file missing: {path}")
        protocol_entries.append(
            {
                "path": str(path.relative_to(repo_root).as_posix()),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    config_entries = {
        arm: {
            "name": ARMS[arm],
            "sha256": canonical_sha256(config),
            "resolved": config,
        }
        for arm, config in configs.items()
    }
    stable = {
        "format_version": 1,
        "authorization": {
            "required_token": "Go",
            "training_or_evaluation_authorized": False,
        },
        "experiment": {
            "arms": list(ARMS),
            "seed": args.seed,
            "batch_size": args.batch_size,
            "smoke_steps": args.smoke_steps,
            "pilot_steps": args.pilot_steps,
        },
        "device": _device_metadata(),
        "source_checkpoint": {
            "path": str(source_checkpoint),
            "bytes": source_checkpoint.stat().st_size,
            "sha256": sha256_file(source_checkpoint),
            "config_path": str(source_config_path.resolve()),
            "config_sha256": sha256_file(source_config_path),
        },
        "dataset": {
            "path": str(data_path),
            "tree_sha256": data_tree_sha256,
            "files": data_files,
            **data_metadata,
        },
        "configs": config_entries,
        "code": {
            "aggregate_sha256": canonical_sha256(code_entries),
            "files": code_entries,
        },
        "protocol": {
            "aggregate_sha256": canonical_sha256(protocol_entries),
            "files": protocol_entries,
        },
    }
    return {
        **stable,
        "experiment_fingerprint": canonical_sha256(stable),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_metadata(repo_root),
    }


def write_immutable_manifest(manifest: dict[str, Any], output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "preflight_manifest.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("experiment_fingerprint") != manifest.get(
            "experiment_fingerprint"
        ):
            raise RuntimeError(
                "preflight manifest fingerprint changed; choose a new "
                f"OutputRoot instead of overwriting {path}"
            )
        return path
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    args = _parse_args()
    manifest = build_manifest(args)
    path = write_immutable_manifest(manifest, args.output_root.resolve())
    print(
        json.dumps(
            {
                "manifest": str(path),
                "experiment_fingerprint": manifest["experiment_fingerprint"],
                "dataset_tree_sha256": manifest["dataset"]["tree_sha256"],
                "source_checkpoint_sha256": manifest["source_checkpoint"][
                    "sha256"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
