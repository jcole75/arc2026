#!/usr/bin/env python3
"""Independently verify the matched NVARC Qwen2B continuation and confirm30 eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any


INPUT_ONLY_PROMPT_CONTRACT = "soft task+augmentation ID, visible input board only"
TASK_VIEW_ID_CONTRACT = (
    "every example from one task shares a fresh task ID; examples from the same "
    "augmentation view share its view ID"
)
ZERO_SUPPORT_CONTRACT = "no support examples consumed; decode the visible input board only"
TASK_RNG_SCOPE = (
    "reset torch, CUDA, Python, and NumPy RNG from base seed and task ID before every task"
)
TASK_SEED_ALGORITHM = "sha256(base_seed|task_id), first 32 bits big-endian"
MASK64 = (1 << 64) - 1


def expected_view_descriptors(count: int, seed: int) -> list[dict[str, Any]]:
    """Rebuild the evaluator's deterministic D4/color augmentation schedule."""
    rng = random.Random(seed)
    views = []
    for index in range(count):
        if index == 0:
            permutation = list(range(10))
        else:
            permutation = list(range(10))
            rng.shuffle(permutation)
        views.append(
            {"id": index, "dihedral": index % 8, "permutation": permutation}
        )
    return views


def verify_view_descriptors(
    payload: dict[str, Any], *, expected_count: int, seed: int, label: str
) -> None:
    expected = expected_view_descriptors(expected_count, seed)
    if payload.get("views") != expected:
        raise ValueError(f"{label}: deterministic augmentation-view schedule drift")


def expected_task_seed(base_seed: int, task_id: str) -> int:
    payload = f"{int(base_seed)}|{task_id}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def splitmix64(value: int) -> int:
    """Mirror the trainer's stateless row sampler for receipt verification."""
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def augmentation_instance_reuse(
    *, seed: int, steps: int, batch_size: int, pairs_per_instance: int, row_count: int
) -> dict[str, Any]:
    """Count exact episode-ID reuse in the trainer's deterministic stream."""
    if min(steps, batch_size, pairs_per_instance, row_count) < 1:
        raise ValueError("stream reuse dimensions must be positive")
    if batch_size % pairs_per_instance:
        raise ValueError("batch size must be divisible by pairs per instance")
    groups_per_step = batch_size // pairs_per_instance
    counts: dict[int, int] = {}
    for ordinal in range(steps * groups_per_step):
        mixed = splitmix64((seed & MASK64) ^ ordinal)
        row_index = mixed % row_count
        counts[row_index] = counts.get(row_index, 0) + 1
    draws = steps * groups_per_step
    repeat_draws = draws - len(counts)
    return {
        "episode_draws": draws,
        "unique_episode_ids": len(counts),
        "repeat_draws": repeat_draws,
        "recurring_episode_ids": sum(value > 1 for value in counts.values()),
        "repeat_draw_fraction": repeat_draws / draws,
        "interpretation": (
            "an augmentation-instance update affects a later forward only on a repeated "
            "episode ID; reusable conditioning otherwise comes from family IDs and the projection"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_phase_provenance(top_config: dict[str, Any]) -> dict[str, Any]:
    """Verify a single-run launch or the documented no-ID to factorized handoff."""
    provenance = top_config.get("phase_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("missing phase provenance")
    no_id = provenance.get("no_id_training", {})
    later = provenance.get("factorized_training_and_evaluation", {})
    current_runner = top_config["input_hashes"]["RUNNER"]["sha256"]
    current_verifier = top_config["input_hashes"]["LONG_VERIFIER"]["sha256"]
    if (
        provenance.get("transition_recorded_before_labels_opened") is not True
        or later.get("runner_sha256") != current_runner
        or later.get("verifier_sha256") != current_verifier
    ):
        raise ValueError("factorized/evaluation phase provenance drift")

    launch_path_value = no_id.get("launch_config_path")
    launch_sha = no_id.get("launch_config_sha256")
    if launch_path_value is None:
        if (
            launch_sha is not None
            or no_id.get("runner_sha256") != current_runner
            or no_id.get("verifier_sha256") != current_verifier
        ):
            raise ValueError("single-run phase provenance drift")
        return provenance

    launch_path = Path(launch_path_value)
    if not launch_path.is_file() or digest(launch_path) != launch_sha:
        raise ValueError("preserved no-ID launch-config hash mismatch")
    launch = load(launch_path)
    if (
        launch.get("schema") != top_config.get("schema")
        or launch.get("input_hashes", {}).get("RUNNER", {}).get("sha256")
        != no_id.get("runner_sha256")
        or launch.get("input_hashes", {}).get("LONG_VERIFIER", {}).get("sha256")
        != no_id.get("verifier_sha256")
    ):
        raise ValueError("preserved no-ID launch receipt drift")
    matched_fields = (
        "base_model",
        "train_steps_per_arm",
        "matched_physical_batch_size",
        "pairs_per_task_augmentation_instance",
        "model_learning_rate",
        "id_learning_rate",
        "confirm_task_ids",
        "evaluation_panel",
        "evaluation_arms",
        "private_test_contract",
    )
    if any(launch.get(key) != top_config.get(key) for key in matched_fields):
        raise ValueError("no-ID launch and handoff recipe mismatch")
    return provenance


def verify_input_only_eval_contract(
    result: dict[str, Any],
    config: dict[str, Any],
    *,
    expected_views: int,
    expected_decode_batch_size: int,
    expected_max_new_tokens: int,
) -> None:
    for label, payload in (("result", result), ("config", config)):
        if payload.get("prompt_contract") != INPUT_ONLY_PROMPT_CONTRACT:
            raise ValueError(f"{label}: visible prompt is not input-board-only")
        if payload.get("ttt_contract") != TASK_VIEW_ID_CONTRACT:
            raise ValueError(f"{label}: task/view ID sharing contract drift")
        if payload.get("task_rng_scope") != TASK_RNG_SCOPE:
            raise ValueError(f"{label}: task-local RNG reset contract drift")
        if payload.get("task_seed_algorithm") != TASK_SEED_ALGORITHM:
            raise ValueError(f"{label}: task seed algorithm drift")
        expected = {
            "steps": 64,
            "train_examples": 64,
            "decode_batch_size": expected_decode_batch_size,
            "max_new_tokens": expected_max_new_tokens,
        }
        drift = {key: payload.get(key) for key, value in expected.items() if payload.get(key) != value}
        if drift:
            raise ValueError(f"{label}: TTT/decode recipe drift: {drift}")
        verify_view_descriptors(
            payload,
            expected_count=expected_views,
            seed=int(payload.get("seed", -1)),
            label=label,
        )

    batch_size = int(result["train_batch_size"])
    if int(result["seed"]) != int(config["seed"]):
        raise ValueError("result/config base seed drift")
    expected_updates = math.ceil(64 / batch_size)
    reports = result.get("task_reports", [])
    if len(reports) != len(result.get("task_ids", [])):
        raise ValueError("task report coverage drift")
    for report in reports:
        task_id = str(report.get("task_id"))
        if (
            int(report.get("training_examples", -1)) != 64
            or int(report.get("train_batch_size", -1)) != batch_size
            or int(report.get("optimizer_steps", -1)) != expected_updates
            or int(report.get("task_seed", -1)) != expected_task_seed(int(result["seed"]), task_id)
        ):
            raise ValueError(f"{task_id}: TTT example/update/seed accounting drift")


def verify_zero_support_eval_contract(
    result: dict[str, Any],
    config: dict[str, Any],
    *,
    expected_views: int,
    expected_decode_batch_size: int,
    expected_max_new_tokens: int,
) -> None:
    """Verify a true input-only decode with no support consumption or updates."""
    for label, payload in (("result", result), ("config", config)):
        if payload.get("prompt_contract") != INPUT_ONLY_PROMPT_CONTRACT:
            raise ValueError(f"{label}: visible prompt is not input-board-only")
        if payload.get("ttt_contract") != ZERO_SUPPORT_CONTRACT:
            raise ValueError(f"{label}: zero-support contract drift")
        if payload.get("task_rng_scope") != TASK_RNG_SCOPE:
            raise ValueError(f"{label}: task-local RNG reset contract drift")
        if payload.get("task_seed_algorithm") != TASK_SEED_ALGORITHM:
            raise ValueError(f"{label}: task seed algorithm drift")
        verify_view_descriptors(
            payload,
            expected_count=expected_views,
            seed=int(payload.get("seed", -1)),
            label=label,
        )
        expected = {
            "steps": 0,
            "train_examples": None,
            "decode_batch_size": expected_decode_batch_size,
            "max_new_tokens": expected_max_new_tokens,
            "prompt_enabled": False,
        }
        drift = {key: payload.get(key) for key, value in expected.items() if payload.get(key) != value}
        if drift:
            raise ValueError(f"{label}: zero-support/decode recipe drift: {drift}")

    if int(result["seed"]) != int(config["seed"]):
        raise ValueError("result/config base seed drift")
    reports = result.get("task_reports", [])
    if len(reports) != len(result.get("task_ids", [])):
        raise ValueError("task report coverage drift")
    for report in reports:
        task_id = str(report.get("task_id"))
        if (
            int(report.get("training_examples", -1)) != 0
            or int(report.get("support_examples_consumed", -1)) != 0
            or int(report.get("optimizer_steps", -1)) != 0
            or int(report.get("prompt_optimizer_steps", -1)) != 0
            or report.get("initial_loss") is not None
            or report.get("final_loss") is not None
            or int(report.get("task_seed", -1)) != expected_task_seed(int(result["seed"]), task_id)
        ):
            raise ValueError(f"{task_id}: zero-support accounting drift")


def candidate_accuracy(candidate: Any, target: list[list[int]]) -> tuple[float, bool]:
    valid = (
        isinstance(candidate, list)
        and len(candidate) == len(target)
        and all(
            isinstance(row, list) and len(row) == len(expected)
            for row, expected in zip(candidate, target, strict=True)
        )
    )
    if not valid:
        return 0.0, False
    cells = sum(map(len, target))
    correct = sum(
        int(actual == expected)
        for row, expected_row in zip(candidate, target, strict=True)
        for actual, expected in zip(row, expected_row, strict=True)
    )
    return correct / cells, True


def independent_score(
    submission: dict[str, Any], solutions: dict[str, Any], task_ids: list[str]
) -> dict[str, Any]:
    exact_tasks: list[str] = []
    query_hits = 0
    total_queries = 0
    cell_scores: list[float] = []
    for task_id in task_ids:
        task_exact = True
        outputs = submission[task_id]
        targets = solutions[task_id]
        if len(outputs) != len(targets):
            raise ValueError(f"query count mismatch for {task_id}")
        for output, target in zip(outputs, targets, strict=True):
            attempts = [candidate_accuracy(output.get(key), target)[0] for key in ("attempt_1", "attempt_2")]
            best = max(attempts)
            total_queries += 1
            query_hits += int(best == 1.0)
            task_exact = task_exact and best == 1.0
            cell_scores.append(best)
        if task_exact:
            exact_tasks.append(task_id)
    return {
        "task_hits": len(exact_tasks),
        "total_tasks": len(task_ids),
        "query_hits": query_hits,
        "total_queries": total_queries,
        "exact_tasks": exact_tasks,
        "macro_best_attempt_cell_accuracy": sum(cell_scores) / len(cell_scores),
    }


def verify_manifest(root: Path, expected: list[dict[str, Any]]) -> None:
    disk = load(root / "SHA256_MANIFEST.json")
    if disk != expected:
        raise ValueError(f"model manifest receipt mismatch: {root}")
    for record in disk:
        path = root / record["path"]
        if path.stat().st_size != int(record["bytes"]) or digest(path) != record["sha256"]:
            raise ValueError(f"model artifact mismatch: {path}")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_private_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the strongest support-trained development arm deterministically."""
    candidates = [
        record for record in records if not str(record.get("arm", "")).endswith("zero_support")
    ]
    if not candidates:
        raise ValueError("no support-trained private candidate records")
    return min(
        candidates,
        key=lambda record: (
            -int(record["task_hits"]),
            -float(record["macro_best_attempt_cell_accuracy"]),
            float(record["ttt_seconds"]),
            float(record["decode_seconds"]),
            str(record["arm"]),
        ),
    )


def conditioning_parameter_count(result: dict[str, Any], hidden_size: int) -> int:
    """Count sparse ID rows plus the dense shared projection."""
    return (
        (
            int(result["family_count"])
            + int(result["augmentation_instance_count"])
        )
        * int(result["id_dim"])
        + int(result["id_dim"])
        * int(result["virtual_tokens"])
        * int(hidden_size)
    )


def verify_deferred_groupwise_long_run(root: Path, top_config: dict[str, Any]) -> int:
    """Seal training and retention without touching excluded holdout labels.

    The independently tuned groupwise evaluator owns the final holdout30 label
    boundary.  This verifier deliberately has no reason to open or hash that
    solution file.
    """
    train_root = root / "train"
    retention_root = root / "pretraining_seen_task_holdout30_airv128"
    required = (
        root / "LONG_CONTINUE_COMPLETE",
        root / "HOLDOUT30_DEFERRED_TO_GROUPWISE_INDEPENDENT_HORIZONS",
        train_root / "LONG_TRAIN_COMPLETE",
        retention_root / "FRONTIER_COMPLETE",
    )
    for marker in required:
        if not marker.is_file():
            raise FileNotFoundError(marker)

    if top_config.get("holdout30_ttt_arms") != []:
        raise ValueError("deferred run unexpectedly preregistered inline holdout arms")
    zero_support_arms = {
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
    }
    if set(top_config.get("evaluation_arms", [])) != zero_support_arms:
        raise ValueError("deferred run evaluation-arm receipt drift")
    if set(top_config.get("retention_zero_support_arms", [])) != zero_support_arms:
        raise ValueError("deferred run retention-arm receipt drift")
    if top_config.get("deferred_holdout_runner") != (
        "run_gh200_nvarc_qwen2b_groupwise_support_strata_frontier.sh"
    ):
        raise ValueError("deferred groupwise runner receipt drift")
    if not all(
        (
            top_config.get("solutions_withheld_until_each_submission_is_finalized"),
            top_config.get("evaluator_processes_receive_solutions") is False,
            top_config.get("evaluator_solution_environment_variable_unset") is True,
            top_config.get("solutions_opened_after_all_submissions_are_finalized") is True,
        )
    ):
        raise ValueError("private label-boundary receipt drift")

    for key, receipt in top_config["input_hashes"].items():
        path = Path(receipt["path"])
        if not path.is_file() or digest(path) != receipt["sha256"]:
            raise ValueError(f"long-run input hash mismatch: {key}")
    base_manifest = Path(top_config["input_hashes"]["MODEL_MANIFEST"]["path"])
    verify_manifest(Path(top_config["base_model"]), load(base_manifest))

    provenance = top_config.get("phase_provenance", {})
    later = provenance.get("factorized_training_and_evaluation", {})
    if (
        provenance.get("transition_recorded_before_labels_opened") is not True
        or later.get("runner_sha256")
        != top_config["input_hashes"]["RUNNER"]["sha256"]
        or later.get("verifier_sha256")
        != top_config["input_hashes"]["LONG_VERIFIER"]["sha256"]
    ):
        raise ValueError("continued-training phase provenance drift")
    launch_path_value = provenance.get("no_id_training", {}).get("launch_config_path")
    if launch_path_value:
        launch_path = Path(launch_path_value)
        if (
            not launch_path.is_file()
            or digest(launch_path)
            != provenance["no_id_training"].get("launch_config_sha256")
        ):
            raise ValueError("preserved no-ID launch receipt drift")
        launch = load(launch_path)
        for key in (
            "base_model",
            "train_steps_per_arm",
            "matched_physical_batch_size",
            "pairs_per_task_augmentation_instance",
            "model_learning_rate",
            "id_learning_rate",
        ):
            if launch.get(key) != top_config.get(key):
                raise ValueError(f"no-ID/factorized training recipe drift: {key}")

    results = {mode: load(train_root / mode / "result.json") for mode in ("none", "factorized")}
    for mode, result in results.items():
        if (
            result.get("status") != "complete"
            or not (train_root / mode / "COMPLETE").is_file()
            or result.get("mode") != mode
            or int(result.get("completed_steps", -1)) != 5000
            or int(result.get("loss_count_total", -1)) != 5000
        ):
            raise ValueError(f"training arm incomplete or drifted: {mode}")
        if int(result["examples_seen_total"]) != 5000 * int(result["batch_size"]):
            raise ValueError(f"training example accounting drift: {mode}")
        verify_manifest(Path(result["final_model"]), result["final_model_manifest"])
    matched_keys = (
        "model", "steps", "batch_size", "pairs_per_instance", "data_rows",
        "model_learning_rate", "max_length", "warmup_steps", "seed",
        "data_files", "family_sha256", "stream_contract",
    )
    for key in matched_keys:
        if results["none"].get(key) != results["factorized"].get(key):
            raise ValueError(f"matched training-arm drift: {key}")
    for key in ("examples_seen_total", "tokens_seen_total", "loss_count_total"):
        if int(results["none"][key]) != int(results["factorized"][key]):
            raise ValueError(f"matched cumulative compute drift: {key}")
    if abs(float(results["none"]["initial_loss_total"]) - float(results["factorized"]["initial_loss_total"])) > 1e-6:
        raise ValueError("zero-initialized ID arm changed initial loss")
    factorized = results["factorized"]
    projection = Path(factorized["conditioning_projection"])
    audit_sidecar = train_root / "factorized" / "pretraining_conditioning.pt"
    if (
        factorized.get("pretraining_conditioning_saved_for_audit_only") is not True
        or digest(projection) != factorized["conditioning_projection_sha256"]
        or digest(audit_sidecar) != factorized["pretraining_conditioning_sha256"]
    ):
        raise ValueError("factorized conditioning artifact drift")

    retention_challenges_path = Path(top_config["input_hashes"]["RETENTION_CHALLENGES"]["path"])
    panel_path = Path(top_config["input_hashes"]["RETENTION_PANEL_RECEIPT"]["path"])
    panel_verify_path = Path(top_config["input_hashes"]["RETENTION_PANEL_VERIFICATION"]["path"])
    retention_challenges, panel, panel_verify = (
        load(retention_challenges_path), load(panel_path), load(panel_verify_path)
    )
    task_ids = sorted(retention_challenges)
    if task_ids != top_config.get("zero_support_task_ids") or len(task_ids) != 30:
        raise ValueError("retention task panel drift")
    if (
        panel.get("status") != "complete"
        or panel.get("seen_by_step") != 5000
        or panel.get("audit_through_step") != 5000
        or panel.get("challenge_sha256") != digest(retention_challenges_path)
        or any(row.get("heldout_exact_pair_selected_through_audit") is not False for row in panel.get("selections", []))
    ):
        raise ValueError("retention panel proof drift")
    if (
        panel_verify.get("status") != "verified"
        or panel_verify.get("sampled_pair_count_replayed") != 640000
        or panel_verify.get("all_heldout_pairs_absent_from_sampled_stream") is not True
        or panel_verify.get("panel_receipt_sha256") != digest(panel_path)
    ):
        raise ValueError("retention replay verification drift")

    analysis_path = retention_root / "analysis.json"
    analysis = load(analysis_path)
    if not (
        analysis.get("frontier_complete") is True
        and analysis.get("prediction_only_required") is True
        and analysis.get("solutions_opened_after_frontier_complete") is True
    ):
        raise ValueError("retention prediction-first scoring drift")
    analyzed = {row["arm"]: row for row in analysis.get("arms", [])}
    receipts = {row["arm"]: row for row in analysis.get("prediction_receipts", [])}
    if set(analyzed) != zero_support_arms or set(receipts) != zero_support_arms:
        raise ValueError("retention arm coverage drift")
    solutions_path = Path(analysis["solutions"])
    solutions = load(solutions_path)
    records = []
    for arm in sorted(zero_support_arms):
        arm_root = retention_root / arm
        result, config = load(arm_root / "result.json"), load(arm_root / "config.json")
        verify_zero_support_eval_contract(
            result, config, expected_views=128,
            expected_decode_batch_size=int(top_config["evaluation_decode_batch_size"]),
            expected_max_new_tokens=920,
        )
        submission_path = arm_root / "submission.json"
        receipt = receipts[arm]
        if (
            digest(arm_root / "result.json") != receipt["result_sha256"]
            or digest(arm_root / "config.json") != receipt["config_sha256"]
            or digest(submission_path) != receipt["submission_sha256"]
        ):
            raise ValueError(f"retention frozen-prediction drift: {arm}")
        score = independent_score(load(submission_path), solutions, task_ids)
        row = analyzed[arm]
        if (
            int(row["exact_task_count"]) != score["task_hits"]
            or abs(float(row["macro_best_attempt_cell_accuracy"]) - score["macro_best_attempt_cell_accuracy"]) > 1e-12
        ):
            raise ValueError(f"retention independent score mismatch: {arm}")
        records.append({"arm": arm, **score, "submission_sha256": digest(submission_path)})

    verification = {
        "schema": "nvarc-qwen2b-taskid-long-training-retention-verification-v1",
        "status": "verified",
        "root": str(root),
        "final_holdout_status": "deferred_to_independently_tuned_groupwise_runner",
        "holdout_solutions_opened_by_this_verifier": False,
        "training": {
            mode: {
                "completed_steps": int(result["completed_steps"]),
                "examples_seen_total": int(result["examples_seen_total"]),
                "tokens_seen_total": int(result["tokens_seen_total"]),
                "elapsed_seconds_total": float(result["elapsed_seconds_total"]),
                "final_loss": float(result["final_loss"]),
                "final_model_manifest_sha256": digest(Path(result["final_model"]) / "SHA256_MANIFEST.json"),
            }
            for mode, result in results.items()
        },
        "projection_sha256": digest(projection),
        "retention_scores": records,
        "retention_analysis_sha256": digest(analysis_path),
        "retention_solutions_sha256": digest(solutions_path),
        "config_sha256": digest(root / "config.json"),
        "verifier_sha256": digest(Path(__file__).resolve()),
    }
    output = root / "verification" / "final_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, verification)
    (output.parent / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


def main() -> int:  # noqa: PLR0912, PLR0915
    root = parse_args().root.resolve()
    top_config = load(root / "config.json")
    if top_config.get("final_holdout_evaluation_mode") == (
        "deferred_groupwise_independent_horizons_v1"
    ):
        return verify_deferred_groupwise_long_run(root, top_config)
    train_root = root / "train"
    eval_root = root / "arc2_holdout30_ttt64_airv128"
    retention_root = root / "pretraining_seen_task_holdout30_airv128"
    required = [root / "LONG_CONTINUE_COMPLETE", train_root / "LONG_TRAIN_COMPLETE", eval_root / "FRONTIER_COMPLETE", retention_root / "FRONTIER_COMPLETE"]
    for marker in required:
        if not marker.is_file():
            raise FileNotFoundError(marker)

    task_ids = top_config["confirm_task_ids"]
    retention_task_ids = top_config["zero_support_task_ids"]
    challenges_path = Path(top_config["input_hashes"]["CHALLENGES"]["path"])
    holdout_manifest_path = Path(top_config["input_hashes"]["HOLDOUT_MANIFEST"]["path"])
    dataset_manifest_path = Path(top_config["input_hashes"]["DATASET_MANIFEST"]["path"])
    challenges = load(challenges_path)
    holdout_manifest = load(holdout_manifest_path)
    dataset_manifest = load(dataset_manifest_path)
    retention_challenges_path = Path(top_config["input_hashes"]["RETENTION_CHALLENGES"]["path"])
    retention_panel_path = Path(top_config["input_hashes"]["RETENTION_PANEL_RECEIPT"]["path"])
    retention_verification_path = Path(top_config["input_hashes"]["RETENTION_PANEL_VERIFICATION"]["path"])
    retention_challenges = load(retention_challenges_path)
    retention_panel = load(retention_panel_path)
    retention_panel_verification = load(retention_verification_path)
    if task_ids != sorted(challenges) or task_ids != holdout_manifest.get("holdout_ids"):
        raise ValueError("ARC-2 holdout30 task panel drift")
    if len(task_ids) != 30 or holdout_manifest.get("holdout_tasks") != 30:
        raise ValueError("ARC-2 holdout30 size drift")
    if dataset_manifest.get("holdout") != {
        "exact_pair_hashes_excluded": 144,
        "excluded_arc_task_ids": 30,
    }:
        raise ValueError("rebuilt-v2 holdout exclusion contract drift")
    dataset_inputs = dataset_manifest.get("inputs", {})
    if not str(dataset_inputs.get("exclude_arc_task_ids", "")).endswith(
        "arc_agi2_eval_holdout30/holdout_ids.txt"
    ) or not str(dataset_inputs.get("holdout_challenges", "")).endswith(
        "arc_agi2_eval_holdout30/arc-agi-2_evaluation_holdout30_challenges.json"
    ):
        raise ValueError("rebuilt-v2 manifest does not identify the bundled holdout inputs")
    if top_config.get("evaluation_panel") != (
        "bundled ARC-2 holdout30 excluded from rebuilt-v2 generation"
    ):
        raise ValueError("long evaluation panel receipt drift")
    if top_config.get("zero_support_evaluation_panel") != (
        "pretraining-seen task families and sampled augmentation rows with different exact pairs absent from the sampled 5000-step stream"
    ):
        raise ValueError("zero-support evaluation panel receipt drift")
    if retention_task_ids != sorted(retention_challenges) or len(retention_task_ids) != 30:
        raise ValueError("pretraining retention panel task drift")
    if (
        retention_panel.get("status") != "complete"
        or retention_panel.get("task_count") != 30
        or retention_panel.get("seen_by_step") != 5000
        or retention_panel.get("audit_through_step") != 5000
        or retention_panel.get("challenge_sha256") != digest(retention_challenges_path)
        or any(row.get("heldout_exact_pair_selected_through_audit") is not False for row in retention_panel.get("selections", []))
    ):
        raise ValueError("pretraining retention panel proof drift")
    if (
        retention_panel_verification.get("status") != "verified"
        or retention_panel_verification.get("task_count") != 30
        or retention_panel_verification.get("sampled_pair_count_replayed") != 640000
        or retention_panel_verification.get("all_heldout_pairs_absent_from_sampled_stream") is not True
        or retention_panel_verification.get("challenge_sha256") != digest(retention_challenges_path)
        or retention_panel_verification.get("panel_receipt_sha256") != digest(retention_panel_path)
    ):
        raise ValueError("independent pretraining retention replay verification drift")
    if (
        not top_config.get("solutions_withheld_until_each_submission_is_finalized")
        or top_config.get("evaluator_processes_receive_solutions") is not False
        or top_config.get("evaluator_solution_environment_variable_unset") is not True
        or top_config.get("solutions_opened_after_all_submissions_are_finalized") is not True
        or "fresh zero task/task-view IDs" not in top_config.get("private_test_contract", "")
    ):
        raise ValueError("long-run private-test contract drift")
    for key, receipt in top_config["input_hashes"].items():
        path = Path(receipt["path"])
        if digest(path) != receipt["sha256"]:
            raise ValueError(f"long-run input hash mismatch: {key}")
    phase_provenance = verify_phase_provenance(top_config)
    base_manifest_path = Path(top_config["input_hashes"]["MODEL_MANIFEST"]["path"])
    verify_manifest(Path(top_config["base_model"]), load(base_manifest_path))

    train_results = {mode: load(train_root / mode / "result.json") for mode in ("none", "factorized")}
    for mode, result in train_results.items():
        if result["status"] != "complete" or not (train_root / mode / "COMPLETE").is_file():
            raise ValueError(f"training arm is not complete: {mode}")
        if result["mode"] != mode or int(result["completed_steps"]) != 5000:
            raise ValueError(f"training recipe drift: {mode}")
        if int(result["loss_count_total"]) != 5000:
            raise ValueError(f"cumulative loss accounting drift: {mode}")
        if int(result["examples_seen_total"]) != 5000 * int(result["batch_size"]):
            raise ValueError(f"cumulative example accounting drift: {mode}")
        if float(result["elapsed_seconds_total"]) < float(result["elapsed_seconds_since_resume"]):
            raise ValueError(f"cumulative elapsed accounting drift: {mode}")
        verify_manifest(Path(result["final_model"]), result["final_model_manifest"])
    matched_keys = (
        "model",
        "steps",
        "batch_size",
        "pairs_per_instance",
        "data_rows",
        "model_learning_rate",
        "max_length",
        "warmup_steps",
        "seed",
        "data_files",
        "family_sha256",
        "stream_contract",
    )
    drift = {
        key: (train_results["none"].get(key), train_results["factorized"].get(key))
        for key in matched_keys
        if train_results["none"].get(key) != train_results["factorized"].get(key)
    }
    if drift:
        raise ValueError(f"matched-arm drift: {drift}")
    if int(train_results["none"]["pairs_per_instance"]) != 4:
        raise ValueError("support pairs were not grouped by augmentation instance")
    if int(train_results["none"].get("augmentation_instance_count", -1)) != 0:
        raise ValueError("no-ID arm unexpectedly allocated augmentation IDs")
    if int(train_results["factorized"].get("augmentation_instance_count", -1)) != int(
        train_results["factorized"]["data_rows"]
    ):
        raise ValueError("factorized augmentation-ID table does not match episode-row count")
    if abs(
        float(train_results["none"]["initial_loss_total"])
        - float(train_results["factorized"]["initial_loss_total"])
    ) > 1e-6:
        raise ValueError("zero-initialized long ID arm changed the initial loss")
    for key in ("examples_seen_total", "tokens_seen_total", "loss_count_total"):
        if int(train_results["none"][key]) != int(train_results["factorized"][key]):
            raise ValueError(f"matched cumulative compute accounting drift: {key}")

    factorized = train_results["factorized"]
    projection = Path(factorized["conditioning_projection"])
    audit_sidecar = train_root / "factorized" / "pretraining_conditioning.pt"
    if not factorized["pretraining_conditioning_saved_for_audit_only"]:
        raise ValueError("full pretraining ID tables are not marked audit-only")
    if digest(projection) != factorized["conditioning_projection_sha256"]:
        raise ValueError("projection checkpoint hash mismatch")
    if digest(audit_sidecar) != factorized["pretraining_conditioning_sha256"]:
        raise ValueError("audit conditioning checkpoint hash mismatch")

    if digest(challenges_path) != top_config["input_hashes"]["CHALLENGES"]["sha256"]:
        raise ValueError("challenge receipt hash mismatch")
    expected_arms = {
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
        "original_no_id_b1",
        "continued_no_id_b1",
        "continued_factorized_model_no_id_b1",
        "continued_factorized_direct_ids_b1",
        "continued_factorized_b1_fresh_ids",
        "continued_no_id_b16_dev_selected",
        "continued_factorized_b16_dev_selected_fresh_ids",
    }
    projection_arms = {
        "continued_factorized_b1_fresh_ids",
        "continued_factorized_b16_dev_selected_fresh_ids",
    }
    direct_id_arms = {"continued_factorized_direct_ids_b1"}
    zero_support_arms = {
        "original_no_id_zero_support",
        "continued_no_id_zero_support",
        "continued_factorized_model_no_id_zero_support",
    }
    ttt_arms = expected_arms - zero_support_arms
    if set(top_config.get("evaluation_arms", [])) != expected_arms:
        raise ValueError("preregistered evaluation-arm receipt drift")
    if set(top_config.get("holdout30_ttt_arms", [])) != ttt_arms:
        raise ValueError("preregistered holdout30 TTT-arm receipt drift")
    if set(top_config.get("retention_zero_support_arms", [])) != zero_support_arms:
        raise ValueError("preregistered retention zero-support-arm receipt drift")
    if top_config.get("holdout30_evaluation_contract") != (
        "reserved exclusively for task-local TTT; every provided support pair must be "
        "consumed; fresh test-task IDs when IDs are enabled; input-board-only AIRV "
        "decoding; no zero-update arm"
    ):
        raise ValueError("preregistered holdout30 evaluation contract drift")
    expected_support_counts = {
        task_id: len(challenges[task_id]["train"]) for task_id in task_ids
    }
    if top_config.get("holdout30_support_pair_counts") != expected_support_counts:
        raise ValueError("preregistered holdout30 support-pair counts drift")
    if not all(1 <= count <= 64 for count in expected_support_counts.values()):
        raise ValueError("64-example TTT stream cannot cover every holdout support pair")
    if top_config.get("holdout30_support_coverage_preflight") != (
        "64-example deterministic pair-major stream covers every provided support pair"
    ):
        raise ValueError("preregistered holdout30 support-coverage preflight drift")
    expected_decode_batch_size = int(top_config.get("evaluation_decode_batch_size", -1))
    if expected_decode_batch_size != 64:
        raise ValueError("preregistered evaluation decode batch must be 64")
    if top_config.get("zero_support_contract") != (
        "no visible support pairs, no support examples consumed, and zero optimizer updates"
    ):
        raise ValueError("preregistered zero-support contract drift")
    actual_ttt_arms = {path.parent.name for path in eval_root.glob("*/result.json")}
    actual_retention_arms = {path.parent.name for path in retention_root.glob("*/result.json")}
    if actual_ttt_arms != ttt_arms or actual_retention_arms != zero_support_arms:
        raise ValueError(f"evaluation arm mismatch: {(actual_ttt_arms ^ ttt_arms) | (actual_retention_arms ^ zero_support_arms)}")

    # Freeze every prediction artifact before opening the solution file or even
    # computing its hash. The separate analyzer supplies the post-frontier path.
    for arm in expected_arms:
        arm_root = (retention_root if arm in zero_support_arms else eval_root) / arm
        for name in ("COMPLETE", "result.json", "config.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
    analysis_path = eval_root / "analysis.json"
    retention_analysis_path = retention_root / "analysis.json"
    analyses = [load(analysis_path), load(retention_analysis_path)]
    if any(
        analysis.get("frontier_complete") is not True
        or analysis.get("prediction_only_required") is not True
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        for analysis in analyses
    ):
        raise ValueError("long scoring did not preserve the post-frontier label boundary")
    if retention_panel.get("solution_sha256") != analyses[1].get("solutions_sha256"):
        raise ValueError("pretraining retention solution receipt drift")
    analysis_by_arm = {row["arm"]: row for analysis in analyses for row in analysis.get("arms", [])}
    prediction_receipts = {row["arm"]: row for analysis in analyses for row in analysis.get("prediction_receipts", [])}
    if set(analysis_by_arm) != expected_arms or set(prediction_receipts) != expected_arms:
        raise ValueError("long post-frontier analysis arm coverage drift")
    solutions_by_arm = {}
    for analysis, arms in zip(analyses, (ttt_arms, zero_support_arms), strict=True):
        solutions_path = Path(analysis["solutions"])
        if analysis["solutions_sha256"] != digest(solutions_path):
            raise ValueError("post-frontier solution receipt hash mismatch")
        solutions = load(solutions_path)
        solutions_by_arm.update({arm: solutions for arm in arms})

    eval_records = []
    for arm in sorted(expected_arms):
        arm_root = (retention_root if arm in zero_support_arms else eval_root) / arm
        arm_task_ids = retention_task_ids if arm in zero_support_arms else task_ids
        result = load(arm_root / "result.json")
        config = load(arm_root / "config.json")
        submission_path = arm_root / "submission.json"
        if result["status"] != "complete" or not (arm_root / "COMPLETE").is_file():
            raise ValueError(f"evaluation arm incomplete: {arm}")
        if result["task_ids"] != arm_task_ids or config["task_ids"] != arm_task_ids:
            raise ValueError(f"task panel drift: {arm}")
        contract_verifier = (
            verify_zero_support_eval_contract
            if arm in zero_support_arms
            else verify_input_only_eval_contract
        )
        contract_verifier(
            result,
            config,
            expected_views=128,
            expected_decode_batch_size=expected_decode_batch_size,
            expected_max_new_tokens=920,
        )
        if arm not in zero_support_arms:
            for report in result["task_reports"]:
                task_id = str(report["task_id"])
                expected_pair_count = len(challenges[task_id]["train"])
                pair_counts = report.get("support_pair_example_counts")
                if (
                    report.get("all_support_pairs_consumed") is not True
                    or not isinstance(pair_counts, list)
                    or len(pair_counts) != expected_pair_count
                    or any(int(count) < 1 for count in pair_counts)
                    or sum(int(count) for count in pair_counts) != int(report["support_examples_consumed"])
                ):
                    raise ValueError(f"{task_id}: full support-pair coverage proof drift")
        if "solutions" in config or "score" in config:
            raise ValueError(f"labels entered pre-prediction config: {arm}")
        if (
            result.get("score") is not None
            or result.get("score_receipt") is not None
            or (arm_root / "score_receipt.json").exists()
        ):
            raise ValueError(f"prediction-only long arm contains inline scoring: {arm}")
        if digest(submission_path) != result["submission_sha256"]:
            raise ValueError(f"submission hash mismatch: {arm}")
        receipt = prediction_receipts[arm]
        if (
            receipt["config_sha256"] != digest(arm_root / "config.json")
            or receipt["result_sha256"] != digest(arm_root / "result.json")
            or receipt["submission_sha256"] != digest(submission_path)
        ):
            raise ValueError(f"frozen-prediction receipt drift: {arm}")
        score = independent_score(load(submission_path), solutions_by_arm[arm], arm_task_ids)
        analyzed = analysis_by_arm[arm]
        if (
            int(score["task_hits"]) != int(analyzed["exact_task_count"])
            or int(score["total_tasks"]) != int(analyzed["task_count"])
            or abs(
                float(score["macro_best_attempt_cell_accuracy"])
                - float(analyzed["macro_best_attempt_cell_accuracy"])
            )
            > 1e-12
        ):
            raise ValueError(f"independent score mismatch for {arm}")
        conditioning = result.get("conditioning_checkpoint")
        if arm in projection_arms and conditioning is None:
            raise ValueError(f"projection arm lacks its projection checkpoint: {arm}")
        if arm in direct_id_arms and conditioning is not None:
            raise ValueError(f"direct-ID ablation unexpectedly loaded a projection: {arm}")
        if conditioning is not None:
            if Path(conditioning) != projection or result["conditioning_checkpoint_sha256"] != digest(projection):
                raise ValueError(f"factorized arm did not reuse only the projection: {arm}")
            if "fresh zero task and task-view rows per task" not in result["conditioning_reuse_contract"]:
                raise ValueError(f"fresh-ID contract missing: {arm}")
        elif result["prompt_enabled"]:
            if "fresh direct-width task and task-view rows per task" not in result["conditioning_reuse_contract"]:
                raise ValueError(f"direct fresh-ID contract missing: {arm}")
        if str(audit_sidecar) in json.dumps(result):
            raise ValueError(f"private evaluation reused pretraining ID rows: {arm}")
        model_path = Path(result["model"])
        model_manifest_path = model_path / "SHA256_MANIFEST.json"
        conditioning_mode = (
            "no-id"
            if not result["prompt_enabled"]
            else "fresh-projected"
            if conditioning is not None
            else "fresh-direct"
        )
        eval_records.append(
            {
                "arm": arm,
                "model": str(model_path),
                "model_manifest_sha256": (
                    digest(model_manifest_path) if model_manifest_path.is_file() else None
                ),
                "conditioning_mode": conditioning_mode,
                "conditioning_projection": conditioning,
                "conditioning_projection_sha256": result.get(
                    "conditioning_checkpoint_sha256"
                ),
                "train_batch_size": result["train_batch_size"],
                "decode_batch_size": result["decode_batch_size"],
                "lora_learning_rate": result["lora_learning_rate"],
                "prompt_learning_rate": result["prompt_learning_rate"],
                "prompt_steps": result["prompt_steps"],
                **score,
                "config_sha256": digest(arm_root / "config.json"),
                "result_sha256": digest(arm_root / "result.json"),
                "submission_sha256": result["submission_sha256"],
                "support_examples_consumed": sum(
                    int(row["support_examples_consumed"]) for row in result["task_reports"]
                ),
                "optimizer_steps": sum(
                    int(row["optimizer_steps"]) for row in result["task_reports"]
                ),
                "ttt_seconds": sum(float(row["ttt_seconds"]) for row in result["task_reports"]),
                "decode_seconds": sum(float(row["decode_seconds"]) for row in result["task_reports"]),
                "max_ttt_peak_allocated_bytes": max(
                    int(row["ttt_peak_allocated_bytes"])
                    for row in result["task_reports"]
                ),
                "max_decode_peak_allocated_bytes": max(
                    int(row["decode_peak_allocated_bytes"])
                    for row in result["task_reports"]
                ),
            }
        )

    selected_private = select_private_candidate(eval_records)
    experiment_root = root.parents[1]
    private_runner = experiment_root / "repo" / "run_nvarc_qwen2b_private_prediction.sh"
    private_verifier = experiment_root / "repo" / "verify_nvarc_qwen2b_private_prediction.py"
    shared_contract_verifier = experiment_root / "repo" / Path(__file__).name
    for implementation in (
        private_runner,
        private_verifier,
        shared_contract_verifier,
    ):
        if not implementation.is_file():
            raise FileNotFoundError(implementation)
    model_config = load(Path(factorized["model"]) / "config.json")
    hidden_size = int(model_config["hidden_size"])
    extra_conditioning_parameters = conditioning_parameter_count(
        factorized, hidden_size
    )
    verification = {
        "status": "verified",
        "root": str(root),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "phase_provenance": phase_provenance,
        "matched_training": {key: train_results["none"][key] for key in matched_keys},
        "matched_cumulative_compute": {
            key: train_results["none"][key]
            for key in ("examples_seen_total", "tokens_seen_total", "loss_count_total")
        },
        "training_compute_by_arm": {
            mode: {
                "elapsed_seconds_total": train_results[mode]["elapsed_seconds_total"],
                "examples_per_second": (
                    train_results[mode]["examples_seen_total"]
                    / train_results[mode]["elapsed_seconds_total"]
                ),
                "peak_allocated_bytes": train_results[mode]["peak_allocated_bytes"],
                "peak_reserved_bytes": train_results[mode]["peak_reserved_bytes"],
                "extra_conditioning_parameters": (
                    extra_conditioning_parameters if mode == "factorized" else 0
                ),
            }
            for mode in ("none", "factorized")
        },
        "compute_matching_scope": (
            "identical examples, non-padding tokens, optimizer steps, physical batch, "
            "base-model parameters, and model LR; not exact FLOP matching because the "
            "factorized arm additionally trains sparse ID tables and a shared projection"
        ),
        "augmentation_instance_reuse": augmentation_instance_reuse(
            seed=int(train_results["factorized"]["seed"]),
            steps=int(train_results["factorized"]["steps"]),
            batch_size=int(train_results["factorized"]["batch_size"]),
            pairs_per_instance=int(train_results["factorized"]["pairs_per_instance"]),
            row_count=int(train_results["factorized"]["data_rows"]),
        ),
        "no_id_train_result_sha256": digest(train_root / "none" / "result.json"),
        "factorized_train_result_sha256": digest(train_root / "factorized" / "result.json"),
        "conditioning_projection_sha256": digest(projection),
        "pretraining_conditioning_audit_sha256": digest(audit_sidecar),
        "post_frontier_analysis_sha256": digest(analysis_path),
        "pretraining_retention_analysis_sha256": digest(retention_analysis_path),
        "private_test_id_safety": "verified projection-only reuse and fresh task/task-view ID receipts",
        "private_selection": {
            "development_selected_arm": selected_private["arm"],
            "selection_policy": (
                "support-trained arms only; maximize exact tasks, then macro best-attempt "
                "cell accuracy, then minimize TTT time, decode time, and arm name"
            ),
            "selection_uses_private_labels": False,
            "implementation": {
                "selection_runner": str(
                    private_runner.parent
                    / "run_selected_nvarc_qwen2b_private_prediction.sh"
                ),
                "selection_runner_sha256": digest(
                    private_runner.parent
                    / "run_selected_nvarc_qwen2b_private_prediction.sh"
                ),
                "runner": str(private_runner),
                "runner_sha256": digest(private_runner),
                "verifier": str(private_verifier),
                "verifier_sha256": digest(private_verifier),
                "shared_contract_verifier": str(shared_contract_verifier),
                "shared_contract_verifier_sha256": digest(shared_contract_verifier),
            },
            "recipe": {
                key: selected_private[key]
                for key in (
                    "model",
                    "model_manifest_sha256",
                    "conditioning_mode",
                    "conditioning_projection",
                    "conditioning_projection_sha256",
                    "train_batch_size",
                    "decode_batch_size",
                    "lora_learning_rate",
                    "prompt_learning_rate",
                )
            },
        },
        "label_safety": (
            "all evaluator processes ran prediction-only without a solutions path; separate "
            "post-frontier analysis and independent verification opened labels afterward"
        ),
        "eval_records": eval_records,
    }
    verification["private_selection"]["recipe"]["prompt_steps"] = (
        64
        if selected_private["prompt_steps"] is None
        else int(selected_private["prompt_steps"])
    )
    verify_root = root / "verification"
    verify_root.mkdir(parents=True, exist_ok=True)
    atomic_json(verify_root / "final_verification.json", verification)
    lines = [
        "# Verified NVARC Qwen2B task-ID continuation on ARC-2 holdout30",
        "",
        "| Arm | TTT batch | Exact tasks | Macro cell | TTT sec | Decode sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in eval_records:
        lines.append(
            f"| {row['arm']} | {row['train_batch_size']} | {row['task_hits']}/{row['total_tasks']} | "
            f"{100 * row['macro_best_attempt_cell_accuracy']:.2f}% | "
            f"{row['ttt_seconds']:.1f} | {row['decode_seconds']:.1f} |"
        )
    report = verify_root / "REPORT.md"
    temporary = report.with_name(report.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report)
    (verify_root / "VERIFY_COMPLETE").touch()
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
