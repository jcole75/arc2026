#!/usr/bin/env python3
"""Verify the label-sealed group-10 family-specific total-horizon frontier."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission
from nvarc_qwen_groupwise_task_id_lora_ttt import consecutive_groups, derive_group_seed
from nvarc_qwen_task_aug_embedding_ttt import atomic_json
from verify_nvarc_qwen2b_groupwise_frontier import LABEL_SAFETY, digest, load


TASK_IDS = [
    "task_3", "task_4", "task_5", "task_7", "task_8",
    "task_15", "task_20", "task_24", "task_29", "task_30",
]
LORA_LRS = (5e-4, 1e-3)
NO_ID_STEPS = (32, 64, 96, 128)
ID_STEPS = (8, 16, 32, 64)
GROUP_SIZE = 10
VIEWS = 4
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    return parser.parse_args()


def lr_label(value: float) -> str:
    return f"{value:.6f}".rstrip("0").replace(".", "p")


def expected_arms() -> dict[str, tuple[float, int, bool]]:
    arms = {}
    for lr in LORA_LRS:
        for steps in ID_STEPS:
            arms[f"factorized_g10_s{steps}_lr{lr_label(lr)}"] = (lr, steps, True)
        for steps in NO_ID_STEPS:
            arms[f"no_id_g10_s{steps}_lr{lr_label(lr)}"] = (lr, steps, False)
    return arms


def close(left: Any, right: float, label: str) -> None:
    if not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label}: {left} != {right}")


def main() -> int:  # noqa: PLR0912, PLR0915
    args = parse_args()
    root = args.root.resolve()
    marker = root / "FRONTIER_COMPLETE"
    prereg_path = root / "frontier_config.json"
    analysis_path = root / "analysis.json"
    for path in (marker, prereg_path, analysis_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    prereg = load(prereg_path)
    if (
        prereg.get("schema") != "nvarc-qwen2b-group10-total-horizon-preregistration-v1"
        or prereg.get("task_ids") != TASK_IDS
        or prereg.get("lora_learning_rates") != list(LORA_LRS)
        or prereg.get("no_id_total_steps") != list(NO_ID_STEPS)
        or prereg.get("factorized_total_steps") != list(ID_STEPS)
        or prereg.get("solutions_not_opened_or_hashed") is not True
    ):
        raise ValueError("horizon preregistration drift")
    repo = Path(prereg["repo"]).resolve()
    frozen_code = {
        "evaluator_sha256": repo / "scripts/nvarc_qwen_groupwise_single_example_task_id_lora_ttt.py",
        "groupwise_dependency_sha256": repo / "scripts/nvarc_qwen_groupwise_task_id_lora_ttt.py",
        "analyzer_sha256": repo / "scripts/analyze_nvarc_qwen2b_groupwise_frontier.py",
        "verifier_sha256": Path(__file__).resolve(),
        "runner_sha256": repo / "scripts/run_local_nvarc_qwen2b_group10_horizon_frontier.sh",
    }
    for key, path in frozen_code.items():
        if prereg.get(key) != digest(path):
            raise ValueError(f"frozen code hash mismatch: {key}")
    challenge_path = Path(prereg["challenges"]).resolve()
    model_path = Path(prereg["model"]).resolve()
    for key, path in (
        ("challenge_sha256", challenge_path),
        ("model_config_sha256", model_path / "config.json"),
        ("model_weights_sha256", model_path / "model.safetensors"),
    ):
        if prereg.get(key) != digest(path):
            raise ValueError(f"frozen input hash mismatch: {key}")

    expected = expected_arms()
    actual = {path.parent.name for path in root.glob("*/result.json")}
    if actual != set(expected):
        raise ValueError(f"arm mismatch: {actual ^ set(expected)}")
    analysis = load(analysis_path)
    analyzed = {row["arm"]: row for row in analysis.get("records", [])}
    if (
        analysis.get("status") != "complete"
        or analysis.get("solutions_opened_after_frontier_complete") is not True
        or analysis.get("task_ids") != TASK_IDS
        or set(analyzed) != set(expected)
        or analysis_path.stat().st_mtime_ns < marker.stat().st_mtime_ns
    ):
        raise ValueError("post-frontier analysis drift")

    expected_group = consecutive_groups(TASK_IDS, GROUP_SIZE)

    def expected_usage_for_step(steps: int) -> dict[str, dict[str, int]]:
        usage: dict[str, dict[str, int]] = {}
        for update in range(steps):
            view, pair = divmod(update % 16, 4)
            view_usage = usage.setdefault(str(view), {})
            view_usage[str(pair)] = view_usage.get(str(pair), 0) + 1
        return usage
    frozen = {}
    initial_losses: dict[tuple[float, int], float] = {}
    for arm, (lora_lr, steps, prompt_enabled) in expected.items():
        arm_root = root / arm
        for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
            if not (arm_root / name).is_file():
                raise FileNotFoundError(arm_root / name)
        config = load(arm_root / "config.json")
        result = load(arm_root / "result.json")
        submission = load(arm_root / "submission.json")
        if (
            (arm_root / "FAILED").exists()
            or (arm_root / "score_receipt.json").exists()
            or "solutions" in config
            or result.get("score") is not None
            or result.get("score_receipt") is not None
            or config.get("label_safety") != LABEL_SAFETY
        ):
            raise ValueError(f"failure or label leak: {arm}")
        if config != {key: result[key] for key in config}:
            raise ValueError(f"config/result drift: {arm}")
        if (
            result.get("status") != "complete"
            or result.get("task_ids") != TASK_IDS
            or set(submission) != set(TASK_IDS)
            or int(result.get("task_group_size", -1)) != GROUP_SIZE
            or int(result.get("physical_batch_size_full_group", -1)) != GROUP_SIZE
            or int(result.get("steps_per_group", -1)) != steps
            or int(result.get("training_examples_per_task", -1)) != steps
            or bool(result.get("prompt_enabled")) != prompt_enabled
            or int(result.get("prompt_steps", -1)) != (min(8, steps) if prompt_enabled else 0)
        ):
            raise ValueError(f"horizon recipe drift: {arm}")
        close(result["lora_learning_rate"], lora_lr, f"LoRA LR {arm}")
        close(result["prompt_learning_rate"], 1e-2, f"prompt LR {arm}")
        groups = result.get("group_reports", [])
        if [row.get("task_ids") for row in groups] != expected_group or len(groups) != 1:
            raise ValueError(f"partition drift: {arm}")
        row = groups[0]
        if (
            int(row.get("group_seed", -1)) != derive_group_seed(SEED, TASK_IDS)
            or int(row.get("optimizer_steps", -1)) != steps
            or int(row.get("prompt_optimizer_steps", -1)) != (min(8, steps) if prompt_enabled else 0)
            or int(row.get("training_examples", -1)) != steps * len(TASK_IDS)
            or int(row.get("training_examples_per_task", -1)) != steps
            or row.get("task_view_pair_example_counts")
            != {task_id: expected_usage_for_step(steps) for task_id in TASK_IDS}
        ):
            raise ValueError(f"compute/stream drift: {arm}")
        for field in ("ttt_seconds", "decode_seconds", "ttt_peak_allocated_bytes", "decode_peak_allocated_bytes"):
            value = float(row.get(field, float("nan")))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid resource metric: {arm} {field}")
        parity_key = (lora_lr, steps)
        initial = float(row["initial_loss"])
        if parity_key in initial_losses and abs(initial - initial_losses[parity_key]) > 1e-6:
            raise ValueError(f"zero-initialization parity drift: {arm}")
        initial_losses.setdefault(parity_key, initial)
        submission_path = arm_root / "submission.json"
        if result.get("submission_sha256") != digest(submission_path):
            raise ValueError(f"submission hash drift: {arm}")
        artifact_names = ("config.json", "result.json", "submission.json", "COMPLETE")
        if max(
            (arm_root / name).stat().st_mtime_ns for name in artifact_names
        ) > marker.stat().st_mtime_ns:
            raise ValueError(f"prediction changed after frontier marker: {arm}")
        hashes = analyzed[arm].get("hashes", {})
        if (
            hashes.get("config_sha256") != digest(arm_root / "config.json")
            or hashes.get("result_sha256") != digest(arm_root / "result.json")
            or hashes.get("submission_sha256") != digest(submission_path)
        ):
            raise ValueError(f"frozen analysis hash drift: {arm}")
        frozen[arm] = (result, submission, analyzed[arm])

    solutions_path = args.solutions.resolve()
    solutions_sha = digest(solutions_path)
    if analysis.get("solutions") != str(solutions_path) or analysis.get("solutions_sha256") != solutions_sha:
        raise ValueError("solutions receipt drift")
    solutions = load(solutions_path)
    records = []
    for arm in expected:
        result, submission, analyzed_row = frozen[arm]
        score = score_submission(submission, solutions, TASK_IDS)
        if analyzed_row.get("score") != score:
            raise ValueError(f"independent score mismatch: {arm}")
        row = result["group_reports"][0]
        records.append({
            "arm": arm,
            "prompt_enabled": result["prompt_enabled"],
            "total_steps": result["steps_per_group"],
            "prompt_steps": result["prompt_steps"],
            "lora_learning_rate": result["lora_learning_rate"],
            "ttt_seconds": row["ttt_seconds"],
            "peak_ttt_allocated_bytes": row["ttt_peak_allocated_bytes"],
            "score": score,
            "submission_sha256": result["submission_sha256"],
        })
    family_best = {}
    for family, prompt_enabled in (("no_id", False), ("factorized", True)):
        candidates = [row for row in records if row["prompt_enabled"] is prompt_enabled]
        family_best[family] = max(
            candidates,
            key=lambda row: (
                row["score"]["exact_task_count"],
                row["score"]["macro_best_attempt_cell_accuracy"],
                -row["ttt_seconds"],
            ),
        )["arm"]
    report = {
        "schema": "nvarc-qwen2b-group10-total-horizon-verification-v1",
        "status": "verified_complete",
        "root": str(root),
        "task_ids": TASK_IDS,
        "family_best": family_best,
        "solutions_sha256": solutions_sha,
        "frontier_config_sha256": digest(prereg_path),
        "analysis_sha256": digest(analysis_path),
        "verifier_sha256": digest(Path(__file__).resolve()),
        "records": records,
    }
    atomic_json(root / "verification.json", report)
    (root / "VERIFY_COMPLETE").touch()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
