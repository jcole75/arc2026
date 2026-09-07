#!/usr/bin/env python3
"""Independently verify a scored support-stratified grouped TTT frontier."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


EXPECTED_ARMS = {
    "original_no_id",
    "continued_no_id",
    "continued_factorized_model_no_id",
    "continued_factorized_fresh_projected_ids",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_model_manifest(model: Path, manifest_path: Path) -> None:
    entries = load(manifest_path)
    require(isinstance(entries, list) and bool(entries), f"empty model manifest: {manifest_path}")
    seen: set[str] = set()
    for entry in entries:
        relative = entry.get("path")
        require(isinstance(relative, str) and relative not in seen, f"invalid model manifest path: {relative}")
        seen.add(relative)
        artifact = (model / relative).resolve()
        require(artifact.is_relative_to(model.resolve()), f"model manifest path escapes root: {relative}")
        require(artifact.is_file(), f"model artifact missing: {artifact}")
        require(artifact.stat().st_size == int(entry["bytes"]), f"model artifact size drift: {artifact}")
        require(sha256(artifact) == entry["sha256"], f"model artifact hash drift: {artifact}")


def candidate_accuracy(candidate: Any, target: list[list[int]]) -> tuple[float, bool]:
    shape_ok = (
        isinstance(candidate, list)
        and len(candidate) == len(target)
        and all(
            isinstance(row, list) and len(row) == len(expected) for row, expected in zip(candidate, target, strict=True)
        )
    )
    if not shape_ok:
        return 0.0, False
    total = sum(len(row) for row in target)
    correct = sum(
        int(cell == expected)
        for row, expected_row in zip(candidate, target, strict=True)
        for cell, expected in zip(row, expected_row, strict=True)
    )
    return correct / total, True


def score(submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]) -> dict[str, Any]:
    exact_tasks = []
    query_scores = []
    valid_shapes = 0
    per_task = {}
    for task_id in task_ids:
        solved = True
        queries = []
        for query_index, target in enumerate(solutions[task_id]):
            attempts = []
            for name in ("attempt_1", "attempt_2"):
                accuracy, shape_ok = candidate_accuracy(submission[task_id][query_index].get(name), target)
                attempts.append(accuracy)
                valid_shapes += int(shape_ok)
            best = max(attempts)
            solved = solved and best == 1.0
            query_scores.append(best)
            queries.append({"attempts": attempts, "best": best})
        if solved:
            exact_tasks.append(task_id)
        per_task[task_id] = {"solved": solved, "queries": queries}
    return {
        "exact_tasks": exact_tasks,
        "exact_task_count": len(exact_tasks),
        "task_count": len(task_ids),
        "macro_best_attempt_cell_accuracy": sum(query_scores) / len(query_scores),
        "valid_shape_attempts": valid_shapes,
        "attempt_count": 2 * len(query_scores),
        "per_task": per_task,
    }


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, solutions_path = args.root.resolve(), args.solutions.resolve()
    prereg_path, analysis_path = root / "frontier_config.json", root / "analysis.json"
    for path in (prereg_path, analysis_path, root / "FRONTIER_COMPLETE", root / "ANALYSIS_COMPLETE"):
        require(path.is_file(), f"required artifact missing: {path}")
    prereg, analysis = load(prereg_path), load(analysis_path)
    require(
        prereg.get("schema") == "nvarc-qwen2b-groupwise-support-strata-preregistration-v1",
        "preregistration schema drift",
    )
    require(set(prereg.get("recipes", {})) == EXPECTED_ARMS, "preregistered arm drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "preregistered label boundary drift")
    require(prereg.get("grouping_uses") == "visible len(task.train) only", "grouping contract drift")
    require(
        analysis.get("status") == "complete"
        and analysis.get("solutions_opened_after_frontier_complete") is True
        and analysis.get("prediction_only_required") is True,
        "analysis label boundary drift",
    )
    require(analysis.get("preregistration_sha256") == sha256(prereg_path), "analysis preregistration drift")
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "analysis solution hash drift")

    selection_path = Path(prereg["selection_path"])
    long_verification_path = Path(prereg["verified_long_run_path"])
    projection_path = Path(prereg["projection_path"])
    require(sha256(selection_path) == prereg["selection_sha256"], "horizon selection hash drift")
    require(
        sha256(long_verification_path) == prereg["verified_long_run_sha256"],
        "verified long-run hash drift",
    )
    require(sha256(projection_path) == prereg["projection_sha256"], "projection file hash drift")
    selection_receipt = load(selection_path)
    require(selection_receipt.get("status") == "verified", "horizon selection is not verified")
    require(load(long_verification_path).get("status") == "verified", "long run is not verified")
    require(
        set(prereg.get("models", {})) == {"MODEL_ORIGINAL", "MODEL_NO_ID", "MODEL_FACTORIZED"},
        "model receipt coverage drift",
    )
    for model_receipt in prereg["models"].values():
        model = Path(model_receipt["path"])
        config = model / "config.json"
        manifest = Path(model_receipt["manifest_path"])
        require(
            config.is_file() and sha256(config) == model_receipt["config_sha256"],
            f"model config drift: {config}",
        )
        require(
            manifest == model / "SHA256_MANIFEST.json"
            and manifest.is_file()
            and sha256(manifest) == model_receipt["manifest_sha256"],
            f"model manifest drift: {manifest}",
        )
        verify_model_manifest(model, manifest)

    require(
        set(prereg.get("inputs", {}))
        == {
            "EVALUATOR",
            "PROJECTED_EVALUATOR",
            "AUDITOR",
            "MERGER",
            "ANALYZER",
            "VERIFIER",
        },
        "frozen code input coverage drift",
    )
    for receipt in prereg["inputs"].values():
        path = Path(receipt["path"])
        require(path.is_file() and sha256(path) == receipt["sha256"], f"frozen code drift: {path}")
    challenges_path = Path(prereg["challenges_path"])
    require(sha256(challenges_path) == prereg["challenge_sha256"], "challenge hash drift")
    challenges = load(challenges_path)
    require(
        all(all("output" not in query for query in task["test"]) for task in challenges.values()), "test label found"
    )
    expected_strata: dict[str, list[str]] = {}
    for task_id, task in sorted(challenges.items()):
        expected_strata.setdefault(str(len(task["train"])), []).append(task_id)
    require(prereg["support_strata"] == expected_strata, "support-stratum partition drift")
    task_ids = sorted(challenges)
    require(analysis.get("task_ids") == task_ids, "analysis task panel drift")
    horizons = prereg.get("independent_horizons", {})
    require(set(horizons) == {"no_id", "fresh_id"}, "independent horizon receipt drift")
    no_id_steps = int(horizons["no_id"]["steps"])
    id_steps = int(horizons["fresh_id"]["steps"])
    prompt_steps = int(horizons["fresh_id"]["prompt_steps"])
    require(0 < prompt_steps <= id_steps, "invalid fresh-ID stopping receipt")
    require(
        int(selection_receipt["no_id"]["steps"]) == no_id_steps
        and int(selection_receipt["fresh_id"]["steps"]) == id_steps
        and int(selection_receipt["fresh_id"]["prompt_steps"]) == prompt_steps,
        "independently selected horizon transfer drift",
    )
    solutions = load(solutions_path)
    analyzed = {row["arm"]: row for row in analysis["records"]}
    require(set(analyzed) == EXPECTED_ARMS, "analysis arm coverage drift")
    recomputed_scores = {}
    arm_hashes = {}

    for arm in sorted(EXPECTED_ARMS):
        arm_root = root / arm
        require((arm_root / "COMPLETE").is_file(), f"arm incomplete: {arm}")
        require(not (arm_root / "FAILED").exists(), f"arm failed: {arm}")
        result_path, submission_path, audit_path = (
            arm_root / "result.json",
            arm_root / "submission.json",
            arm_root / "prediction_audit.json",
        )
        result, submission, audit = load(result_path), load(submission_path), load(audit_path)
        require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm}")
        require(
            audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None,
            f"audit drift: {arm}",
        )
        require(audit.get("result_sha256") == sha256(result_path), f"result hash drift: {arm}")
        require(audit.get("submission_sha256") == sha256(submission_path), f"submission hash drift: {arm}")
        require(result.get("task_ids") == task_ids and set(submission) == set(task_ids), f"task drift: {arm}")
        projected = arm == "continued_factorized_fresh_projected_ids"
        expected_steps = id_steps if projected else no_id_steps
        selected_lr = float(
            selection_receipt["fresh_id" if projected else "no_id"]["lora_learning_rate"]
        )
        selected_prompt_lr = float(selection_receipt["fresh_id"]["prompt_learning_rate"])
        require(int(result["global_optimizer_updates"]) == expected_steps * len(expected_strata), f"global update drift: {arm}")
        require(int(result["task_update_contributions"]) == expected_steps * len(task_ids), f"task update drift: {arm}")
        require(int(result["training_examples"]) == expected_steps * len(task_ids), f"example accounting drift: {arm}")
        for support_count, tasks in expected_strata.items():
            rates = result["stratum_learning_rates"][support_count]
            size = len(tasks)
            require(
                math.isclose(
                    float(rates["prompt_learning_rate"]),
                    selected_prompt_lr * size / 30 if projected else 0.0,
                ),
                f"prompt LR drift: {arm}/{support_count}",
            )
            require(
                math.isclose(float(rates["lora_learning_rate"]), selected_lr * size / 30),
                f"LoRA LR drift: {arm}/{support_count}",
            )
            stratum_result = load(
                root / arm / "strata" / f"support_{support_count}" / "result.json"
            )
            group = stratum_result["group_reports"][0]
            require(int(group["optimizer_steps"]) == expected_steps, f"stratum step drift: {arm}/{support_count}")
            pair_counts = group.get("task_view_pair_example_counts", {})
            require(set(pair_counts) == set(tasks), f"support-pair task coverage drift: {arm}/{support_count}")
            for task_id in tasks:
                expected_pairs = len(challenges[task_id]["train"])
                views = pair_counts[task_id]
                require(set(map(int, views)) == set(range(4)), f"training-view coverage drift: {arm}/{task_id}")
                for counts in views.values():
                    require(
                        set(map(int, counts)) == set(range(expected_pairs))
                        and all(int(value) > 0 for value in counts.values()),
                        f"visible support-pair coverage drift: {arm}/{task_id}",
                    )
        recipe = result["matched_recipe"]
        require(int(recipe.get("steps_per_group", -1)) == expected_steps, f"recipe horizon drift: {arm}")
        if projected:
            require(recipe.get("prompt_enabled") is True, "projected arm disabled IDs")
            require(
                recipe.get("conditioning_checkpoint_sha256") == prereg["projection_sha256"], "projection hash drift"
            )
            require(int(recipe.get("prompt_steps", -1)) == prompt_steps, "projected prompt stopping drift")
            require(recipe.get("conditioning_projection_trainable") is False, "projection was trainable")
        else:
            require(recipe.get("prompt_enabled") is False, f"no-ID arm enabled IDs: {arm}")
            require(recipe.get("conditioning_checkpoint_sha256") is None, f"no-ID arm reused projection: {arm}")
        recomputed = score(submission, solutions, task_ids)
        require(recomputed == analyzed[arm]["score"], f"independent score mismatch: {arm}")
        recomputed_scores[arm] = recomputed
        arm_hashes[arm] = {
            "result_sha256": sha256(result_path),
            "submission_sha256": sha256(submission_path),
            "prediction_audit_sha256": sha256(audit_path),
        }

    selected = min(
        EXPECTED_ARMS,
        key=lambda arm: (
            -recomputed_scores[arm]["exact_task_count"],
            -recomputed_scores[arm]["macro_best_attempt_cell_accuracy"],
            float(analyzed[arm]["ttt_seconds"]),
            arm,
        ),
    )
    require(selected == analysis.get("selected_arm"), "selected arm drift")
    verification = {
        "schema": "nvarc-groupwise-support-strata-frontier-verification-v1",
        "status": "verified",
        "selected_arm": selected,
        "independent_horizons": horizons,
        "task_ids": task_ids,
        "support_strata": expected_strata,
        "private_test_id_safety": "verified projection-only reuse and fresh zero task/task-view rows",
        "solutions_sha256": sha256(solutions_path),
        "solutions_opened_after_frontier_complete": True,
        "preregistration_sha256": sha256(prereg_path),
        "analysis_sha256": sha256(analysis_path),
        "scores": recomputed_scores,
        "arm_hashes": arm_hashes,
    }
    atomic_json(args.output.resolve(), verification)
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
