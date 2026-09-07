#!/usr/bin/env python3
"""Freeze matched step0/candidate LLaDA confirm20 plans from an audited dev curve."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def manifest_hashes(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        rows[relative.removeprefix("*").removeprefix("./")] = digest
    return rows


def adapter_identity(path: Path) -> dict[str, Any]:
    files = {
        "adapter_model_sha256": path / "adapter_model.safetensors",
        "adapter_config_sha256": path / "adapter_config.json",
        "checkpoint_receipt_sha256": path / "checkpoint_receipt.json",
    }
    if not all(candidate.is_file() for candidate in files.values()):
        raise ValueError(f"incomplete adapter checkpoint: {path}")
    receipt = load(files["checkpoint_receipt_sha256"])
    return {
        "path": str(path.resolve()),
        **{key: sha256(candidate) for key, candidate in files.items()},
        "source_step": int(receipt["step"]),
    }


def require_audited_dev(archive: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = archive / "AUDIT.json"
    marker = archive / "AUDIT_COMPLETE"
    plan_path = archive / "plan.json"
    outer_manifest_path = archive / "SHA256SUMS"
    run_manifest_path = archive / "RUN_SHA256SUMS"
    if not all(path.is_file() for path in (audit_path, marker, plan_path, outer_manifest_path, run_manifest_path)):
        raise ValueError("development archive is not audit-complete")
    if marker.read_text(encoding="utf-8").strip() != sha256(audit_path):
        raise ValueError("development audit marker drift")
    outer_manifest = manifest_hashes(outer_manifest_path)
    for relative, path in (
        ("AUDIT.json", audit_path),
        ("plan.json", plan_path),
        ("RUN_SHA256SUMS", run_manifest_path),
    ):
        if outer_manifest.get(relative) != sha256(path):
            raise ValueError(f"development outer manifest drift: {relative}")
    audit = load(audit_path)
    plan = load(plan_path)
    required = (
        audit.get("status") == "AUDITED",
        audit.get("label_safe") is True,
        audit.get("hash_clean") is True,
        audit.get("finite_training_metrics") is True,
        audit.get("strict_development_gain") is True,
        audit.get("decision") == "ADVANCE_ONE_CHECKPOINT_TO_ARC15_CONFIRM20",
    )
    if not all(required):
        raise ValueError("development audit did not authorize one confirmation checkpoint")
    selected = int(audit.get("selected_checkpoint", -1))
    if selected <= 0 or selected not in [int(value) for value in plan["training"]["evaluation_checkpoints"]]:
        raise ValueError("invalid selected development checkpoint")
    return plan, audit


def build_plans(
    *,
    archive: Path,
    panel_preflight: Path,
    challenges: Path,
    runner: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    source_plan, audit = require_audited_dev(archive)
    panel = load(panel_preflight)
    if panel.get("status") != "frozen_panel_preflight_only":
        raise ValueError("confirmation panel status drift")
    expected_ids = [str(value) for value in source_plan["confirmation"]["task_ids"]]
    if panel.get("natural_task_ids") != expected_ids or sorted(panel["longest_context_first_task_ids"]) != sorted(
        expected_ids
    ):
        raise ValueError("confirmation task panel drift")
    if panel["prompt_accounting"]["challenge_sha256"] != sha256(challenges):
        raise ValueError("confirmation challenge identity drift")
    if panel["prompt_accounting"]["llada_runner_sha256"] != source_plan["runtime"]["llada_runner_sha256"]:
        raise ValueError("confirmation LLaDA runtime drift")

    selected = int(audit["selected_checkpoint"])
    identities = {
        "step0": adapter_identity(archive / "run" / "checkpoint-000000"),
        "selected": adapter_identity(archive / "run" / f"checkpoint-{selected:06d}"),
    }
    run_manifest = manifest_hashes(archive / "RUN_SHA256SUMS")
    for name, step in (("step0", 0), ("selected", selected)):
        expected = audit["adapters"][str(step)]
        for key in (
            "adapter_model_sha256",
            "adapter_config_sha256",
            "checkpoint_receipt_sha256",
        ):
            if identities[name][key] != expected[key]:
                raise ValueError(f"audited {name} adapter drift for {key}")
        checkpoint = archive / "run" / f"checkpoint-{step:06d}"
        for filename, key in (
            ("adapter_model.safetensors", "adapter_model_sha256"),
            ("adapter_config.json", "adapter_config_sha256"),
            ("checkpoint_receipt.json", "checkpoint_receipt_sha256"),
        ):
            relative = f"checkpoint-{step:06d}/{filename}"
            if (
                run_manifest.get(relative) != identities[name][key]
                or sha256(checkpoint / filename) != identities[name][key]
            ):
                raise ValueError(f"development run manifest drift: {relative}")

    runtime_keys = (
        "python",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "safetensors",
        "accelerate",
    )
    package_versions = source_plan["runtime"]["package_versions"]
    common = {
        "format_version": 1,
        "panel": {
            "task_ids": panel["longest_context_first_task_ids"],
            "task_count": 20,
            "query_count": 20,
            "challenge_sha256": panel["prompt_accounting"]["challenge_sha256"],
            "role": "untouched_confirmation_only_longest_context_first",
            "prompt_accounting_sha256": sha256(panel_preflight),
        },
        "model": source_plan["model"],
        "ttt": {
            "steps": 0,
            "evaluation_checkpoints": [0],
            "seed": int(source_plan["evaluation"]["seed"]),
            "activation_checkpointing": None,
            "learning_rate": float(source_plan["training"]["learning_rate"]),
            "embedding_learning_rate": float(source_plan["training"]["embedding_learning_rate"]),
            "betas": source_plan["training"]["betas"],
            "weight_decay": float(source_plan["training"]["weight_decay"]),
            "warmup_steps": 0,
            "cosine_cycles": float(source_plan["training"]["cosine_cycles"]),
            "early_stop_on_zero_shot_agreement": False,
        },
        "inference": {
            "recursions": int(source_plan["evaluation"]["recursions"]),
            "infer_augs": int(source_plan["evaluation"]["infer_augs"]),
            "batch_size": int(source_plan["evaluation"]["batch_size"]),
            "num_guesses": int(source_plan["evaluation"]["num_guesses"]),
            "shape_source": source_plan["evaluation"]["shape_source"],
            "seed_scope": "panel_offset_v1",
        },
        "runtime": {
            "runner_sha256": sha256(runner),
            "llada_runner_sha256": source_plan["runtime"]["llada_runner_sha256"],
            "inference_autocast_dtype": "bfloat16",
            "package_versions": {key: package_versions[key] for key in runtime_keys},
            "host": "local RTX 3090",
        },
        "label_safety": {
            "runner_accepts_solution_argument": False,
            "test_outputs_used_for_training": False,
            "test_outputs_used_for_generation": False,
            "scoring": "offline only after both matched arms freeze",
        },
        "selection_provenance": {
            "dev_archive": str(archive.resolve()),
            "dev_plan_sha256": sha256(archive / "plan.json"),
            "dev_audit_sha256": sha256(archive / "AUDIT.json"),
            "selected_checkpoint": selected,
            "confirmation_must_not_reselect_settings": True,
        },
    }
    plans: dict[str, dict[str, Any]] = {}
    for name in ("step0", "selected"):
        plans[name] = {
            **common,
            "protocol": "architects-lladamix-nvarc-v2-global-qlora-confirm20-v1",
            "run_id": f"architects_lladamix_nvarc_v2_confirm20_{name}_step{identities[name]['source_step']}_local3090",
            "initial_adapter": identities[name],
            "arm": name,
            "promotion": {
                "direct_kaggle_promotion_allowed": False,
                "matched_step0_comparison_required": True,
                "selected_must_beat_step0_without_losing_any_step0_exact_task": True,
            },
        }
    receipt = {
        "format_version": 1,
        "status": "plans_frozen_not_launched",
        "dev_archive": str(archive.resolve()),
        "selected_checkpoint": selected,
        "panel_preflight_sha256": sha256(panel_preflight),
        "runner_sha256": sha256(runner),
        "adapter_identities": identities,
        "confirmation_labels_opened": False,
    }
    return plans, receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-archive", type=Path, required=True)
    parser.add_argument("--panel-preflight", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing existing output: {args.output_dir}")
    try:
        plans, receipt = build_plans(
            archive=args.dev_archive.resolve(),
            panel_preflight=args.panel_preflight.resolve(),
            challenges=args.challenges.resolve(),
            runner=args.runner.resolve(),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    args.output_dir.mkdir(parents=True)
    for name, plan in plans.items():
        atomic_json(args.output_dir / f"{name}_plan.json", plan)
    receipt["plan_sha256s"] = {name: sha256(args.output_dir / f"{name}_plan.json") for name in plans}
    atomic_json(args.output_dir / "SELECTION_RECEIPT.json", receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
