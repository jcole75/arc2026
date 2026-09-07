#!/usr/bin/env python3
"""Verify a label-free support-stratified private prediction replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


ARM_MODELS = {
    "original_no_id": "MODEL_ORIGINAL",
    "continued_no_id": "MODEL_NO_ID",
    "continued_factorized_model_no_id": "MODEL_FACTORIZED",
    "continued_factorized_fresh_projected_ids": "MODEL_FACTORIZED",
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def verify_model_manifest(model: Path, manifest_path: Path) -> None:
    entries = load(manifest_path)
    require(isinstance(entries, list) and bool(entries), "selected model manifest is empty")
    seen: set[str] = set()
    for entry in entries:
        relative = entry.get("path")
        require(isinstance(relative, str) and relative not in seen, f"invalid selected model artifact: {relative}")
        seen.add(relative)
        artifact = (model / relative).resolve()
        require(artifact.is_relative_to(model.resolve()), f"selected model artifact escapes root: {relative}")
        require(artifact.is_file(), f"selected model artifact missing: {artifact}")
        require(artifact.stat().st_size == int(entry["bytes"]), f"selected model artifact size drift: {artifact}")
        require(sha256(artifact) == entry["sha256"], f"selected model artifact hash drift: {artifact}")


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and bool(row) for row in value)
        and len({len(row) for row in value}) == 1
        and all(
            type(cell) is int and 0 <= cell <= 9
            for row in value
            for cell in row
        )
    )


def validate_submission(
    submission: dict[str, Any], challenges: dict[str, Any], task_ids: list[str]
) -> int:
    require(set(submission) == set(task_ids), "private submission task coverage drift")
    query_count = 0
    for task_id in task_ids:
        queries = challenges[task_id]["test"]
        outputs = submission[task_id]
        require(len(outputs) == len(queries), f"private query coverage drift: {task_id}")
        query_count += len(queries)
        for output in outputs:
            require(
                set(output) == {"attempt_1", "attempt_2"},
                f"private attempt schema drift: {task_id}",
            )
            require(
                valid_grid(output["attempt_1"]) and valid_grid(output["attempt_2"]),
                f"invalid private prediction grid: {task_id}",
            )
    return query_count


def expected_recipe(
    private: dict[str, Any], frontier: dict[str, Any], final: dict[str, Any]
) -> dict[str, Any]:
    arm = final["selected_arm"]
    require(arm in ARM_MODELS, f"unsupported selected arm: {arm}")
    projected = arm == "continued_factorized_fresh_projected_ids"
    horizon = final["independent_horizons"]["fresh_id" if projected else "no_id"]
    model = frontier["models"][ARM_MODELS[arm]]
    return {
        "selected_arm": arm,
        "model": model["path"],
        "model_config_sha256": model["config_sha256"],
        "model_manifest_path": model["manifest_path"],
        "model_manifest_sha256": model["manifest_sha256"],
        "conditioning_mode": "projected" if projected else "disabled",
        "projection": frontier["projection_path"] if projected else None,
        "projection_sha256": frontier["projection_sha256"] if projected else None,
        "steps": int(horizon["steps"]),
        "prompt_steps": int(horizon["prompt_steps"]) if projected else 0,
        "lora_learning_rate_group30": float(horizon["lora_learning_rate_group30"]),
        "prompt_learning_rate_group30": (
            float(horizon["prompt_learning_rate_group30"]) if projected else 0.0
        ),
    }


def main() -> int:  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    marker = root / "PRIVATE_VERIFY_COMPLETE"
    marker.unlink(missing_ok=True)
    private_path = root / "private_config.json"
    require(private_path.is_file(), f"private configuration missing: {private_path}")
    private = load(private_path)
    required_private = {
        "schema": "nvarc-qwen2b-groupwise-private-prediction-v1",
        "status": "preregistered_label_free",
        "views": 128,
        "training_views": 4,
        "decode_batch_size": 64,
        "max_new_tokens": 920,
        "seed": 42,
        "grouping_contract": "visible len(task.train) only",
        "solutions_argument_supported": False,
        "solutions_environment_unset": True,
        "fresh_private_task_and_view_ids": True,
    }
    drift = {
        key: {"expected": expected, "actual": private.get(key)}
        for key, expected in required_private.items()
        if private.get(key) != expected
    }
    require(not drift, f"private preregistration drift: {drift}")

    final_path = Path(private["final_verification_path"])
    frontier_path = Path(private["frontier_config_path"])
    challenge_path = Path(private["challenge_path"])
    require(final_path.is_file() and frontier_path.is_file(), "frontier provenance missing")
    require(challenge_path.is_file(), "private challenge file missing")
    require(sha256(final_path) == private["final_verification_sha256"], "final verification hash drift")
    require(sha256(frontier_path) == private["frontier_config_sha256"], "frontier config hash drift")
    require(sha256(challenge_path) == private["challenge_sha256"], "private challenge hash drift")
    final, frontier, challenges = load(final_path), load(frontier_path), load(challenge_path)
    require(final.get("status") == "verified", "final frontier is not verified")
    require(
        final.get("preregistration_sha256") == sha256(frontier_path),
        "final verification does not bind frontier config",
    )
    require(isinstance(challenges, dict) and bool(challenges), "private challenge set is empty")
    for task_id, task in challenges.items():
        require(bool(task.get("train")) and bool(task.get("test")), f"empty private task: {task_id}")
        require(
            all(set(query) == {"input"} for query in task["test"]),
            f"private test label or metadata found: {task_id}",
        )

    recipe = expected_recipe(private, frontier, final)
    recipe_drift = {
        key: {"expected": expected, "actual": private.get(key)}
        for key, expected in recipe.items()
        if private.get(key) != expected
    }
    require(not recipe_drift, f"selected private recipe drift: {recipe_drift}")
    model_config = Path(private["model"]) / "config.json"
    require(
        model_config.is_file() and sha256(model_config) == private["model_config_sha256"],
        "selected private model config drift",
    )
    model_manifest = Path(private["model_manifest_path"])
    require(
        model_manifest == Path(private["model"]) / "SHA256_MANIFEST.json"
        and model_manifest.is_file()
        and sha256(model_manifest) == private["model_manifest_sha256"],
        "selected private model manifest drift",
    )
    verify_model_manifest(Path(private["model"]), model_manifest)
    if private["conditioning_mode"] == "projected":
        projection = Path(private["projection"])
        require(
            projection.is_file() and sha256(projection) == private["projection_sha256"],
            "private projection drift",
        )
    else:
        require(
            private.get("projection") is None and private.get("projection_sha256") is None,
            "no-ID private run unexpectedly references a projection",
        )

    expected_input_keys = {
        "EVALUATOR",
        "PROJECTED_EVALUATOR",
        "AUDITOR",
        "MERGER",
        "VERIFIER",
        "RUNNER",
    }
    require(set(private.get("inputs", {})) == expected_input_keys, "private frozen-code coverage drift")
    for key, receipt in private["inputs"].items():
        path = Path(receipt["path"])
        require(path.is_file() and sha256(path) == receipt["sha256"], f"private code drift: {key}")
    require(
        Path(private["inputs"]["VERIFIER"]["path"]).resolve() == Path(__file__).resolve(),
        "private verifier path drift",
    )

    expected_strata: dict[str, list[str]] = {}
    for task_id, task in sorted(challenges.items()):
        expected_strata.setdefault(str(len(task["train"])), []).append(task_id)
    require(private["support_strata"] == expected_strata, "private support-stratum drift")
    require(load(root / "support_strata.json") == expected_strata, "support-strata file drift")
    task_ids = sorted(challenges)
    projected = private["conditioning_mode"] == "projected"
    stratum_hashes: dict[str, Any] = {}
    total_updates = total_examples = 0
    for support_count, tasks in sorted(expected_strata.items(), key=lambda item: int(item[0])):
        stratum = root / "strata" / f"support_{support_count}"
        paths = {name: stratum / name for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")}
        require((stratum / "COMPLETE").is_file(), f"private stratum incomplete: {support_count}")
        require(not (stratum / "FAILED").exists(), f"private stratum failed: {support_count}")
        require(all(path.is_file() for path in paths.values()), f"private stratum artifact missing: {support_count}")
        config, result, submission, audit = (load(paths[name]) for name in paths)
        require(config.get("task_ids") == tasks and result.get("task_ids") == tasks, f"private stratum task drift: {support_count}")
        require(result.get("status") == "complete", f"private result incomplete: {support_count}")
        require(result.get("score") is None and result.get("score_receipt") is None, f"private inline score found: {support_count}")
        require("solutions" not in config and "solutions" not in result, f"private solution reference found: {support_count}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"private audit drift: {support_count}")
        for key, name in (("config_sha256", "config.json"), ("result_sha256", "result.json"), ("submission_sha256", "submission.json")):
            require(audit.get(key) == sha256(paths[name]), f"private stratum hash drift: {support_count}/{key}")
        validate_submission(submission, challenges, tasks)
        size = len(tasks)
        expected_lora_lr = float(private["lora_learning_rate_group30"]) * size / 30
        expected_prompt_lr = float(private["prompt_learning_rate_group30"]) * size / 30 if projected else 0.0
        expected_fields = {
            "model": str(Path(private["model"]).resolve()),
            "challenges": str(challenge_path.resolve()),
            "challenge_sha256": sha256(challenge_path),
            "task_group_size": size,
            "mode": "factorized",
            "prompt_enabled": projected,
            "training_view_count": 4,
            "decode_view_count": 128,
            "virtual_tokens": 1,
            "steps_per_group": int(private["steps"]),
            "prompt_steps": int(private["prompt_steps"]) if projected else 0,
            "lora_r": 16,
            "lora_alpha": 16,
            "decode_batch_size": 64,
            "max_new_tokens": 920,
            "seed": 42,
        }
        for label, payload in (("config", config), ("result", result)):
            local_drift = {
                key: {"expected": expected, "actual": payload.get(key)}
                for key, expected in expected_fields.items()
                if payload.get(key) != expected
            }
            require(not local_drift, f"private {label} recipe drift: {support_count}/{local_drift}")
            require(math.isclose(float(payload["lora_learning_rate"]), expected_lora_lr), f"private LoRA LR drift: {support_count}")
            require(math.isclose(float(payload["prompt_learning_rate"]), expected_prompt_lr), f"private prompt LR drift: {support_count}")
        groups = result.get("group_reports")
        require(isinstance(groups, list) and len(groups) == 1, f"private stratum group drift: {support_count}")
        group = groups[0]
        require(group.get("task_ids") == tasks and int(group.get("physical_batch_size", -1)) == size, f"private physical batch drift: {support_count}")
        require(int(group.get("optimizer_steps", -1)) == int(private["steps"]), f"private update drift: {support_count}")
        require(int(group.get("training_examples", -1)) == int(private["steps"]) * size, f"private example drift: {support_count}")
        usage = group.get("task_view_pair_example_counts", {})
        require(set(usage) == set(tasks), f"private support task coverage drift: {support_count}")
        for task_id in tasks:
            require(set(map(int, usage[task_id])) == set(range(4)), f"private training-view coverage drift: {task_id}")
            expected_pairs = set(range(len(challenges[task_id]["train"])))
            for counts in usage[task_id].values():
                require(set(map(int, counts)) == expected_pairs and all(int(value) > 0 for value in counts.values()), f"private support-pair exposure drift: {task_id}")
        if projected:
            require(result.get("conditioning_checkpoint_sha256") == private["projection_sha256"], f"private projection receipt drift: {support_count}")
            require(result.get("conditioning_projection_trainable") is False, f"private projection was trainable: {support_count}")
            require("fresh zero low-rank task and task/view rows" in result.get("conditioning_reuse_contract", ""), f"private fresh-ID contract missing: {support_count}")
        else:
            require(result.get("conditioning_checkpoint_sha256") is None, f"private no-ID projection leak: {support_count}")
            require(int(result.get("prompt_trainable_parameters", -1)) == 0, f"private no-ID prompt enabled: {support_count}")
        require("pretraining_conditioning.pt" not in json.dumps({"config": config, "result": result}), f"private pretraining ID table reference: {support_count}")
        total_updates += int(group["optimizer_steps"])
        total_examples += int(group["training_examples"])
        stratum_hashes[support_count] = {name.replace(".json", "_sha256"): sha256(path) for name, path in paths.items()}

    prediction = root / "prediction"
    merged_paths = {name: prediction / name for name in ("result.json", "submission.json", "prediction_audit.json")}
    require((prediction / "COMPLETE").is_file(), "merged private prediction incomplete")
    require(not (prediction / "FAILED").exists(), "merged private prediction failed")
    require(all(path.is_file() for path in merged_paths.values()), "merged private artifact missing")
    merged_result, merged_submission, merged_audit = (load(merged_paths[name]) for name in merged_paths)
    require(merged_result.get("status") == "complete", "merged private result incomplete")
    require(merged_result.get("score") is None and merged_result.get("score_receipt") is None, "merged private score found")
    require(merged_audit.get("status") == "verified_prediction_only" and merged_audit.get("score_state") is None, "merged private audit drift")
    require(merged_audit.get("result_sha256") == sha256(merged_paths["result.json"]), "merged private result hash drift")
    require(merged_audit.get("submission_sha256") == sha256(merged_paths["submission.json"]), "merged private submission hash drift")
    require(merged_result.get("task_ids") == task_ids, "merged private task drift")
    require(int(merged_result.get("global_optimizer_updates", -1)) == total_updates, "merged private update accounting drift")
    require(int(merged_result.get("training_examples", -1)) == total_examples, "merged private example accounting drift")
    query_count = validate_submission(merged_submission, challenges, task_ids)
    verification = {
        "schema": "nvarc-qwen2b-groupwise-private-prediction-verification-v1",
        "status": "verified_private_prediction",
        "selected_arm": private["selected_arm"],
        "conditioning_mode": private["conditioning_mode"],
        "task_count": len(task_ids),
        "query_count": query_count,
        "support_strata": expected_strata,
        "challenge_sha256": sha256(challenge_path),
        "private_config_sha256": sha256(private_path),
        "final_verification_sha256": sha256(final_path),
        "frontier_config_sha256": sha256(frontier_path),
        "model_config_sha256": sha256(model_config),
        "model_manifest_sha256": sha256(model_manifest),
        "projection_sha256": private["projection_sha256"],
        "stratum_hashes": stratum_hashes,
        "merged_result_sha256": sha256(merged_paths["result.json"]),
        "merged_submission_sha256": sha256(merged_paths["submission.json"]),
        "merged_prediction_audit_sha256": sha256(merged_paths["prediction_audit.json"]),
        "score_state": None,
        "private_test_id_safety": "fresh zero task and task/view rows per private support stratum; frozen projection only when selected",
        "label_safety": {
            "private_test_records_are_input_only": True,
            "solutions_argument_supported": False,
            "solutions_environment_unset": True,
            "support_grouping_uses_visible_train_count_only": True,
            "prediction_finalized_without_scoring": True,
        },
    }
    output = root / "private_prediction_verification.json"
    atomic_json(output, verification)
    marker.touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
