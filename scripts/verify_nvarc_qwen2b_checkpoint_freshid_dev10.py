#!/usr/bin/env python3
"""Verify a prediction-first intermediate-checkpoint fresh-ID development gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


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
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_manifest(model: Path, manifest: Path) -> None:
    entries = load(manifest)
    require(isinstance(entries, list) and bool(entries), f"empty model manifest: {manifest}")
    seen: set[str] = set()
    for entry in entries:
        relative = entry.get("path")
        require(isinstance(relative, str) and relative not in seen, f"invalid manifest entry: {relative}")
        seen.add(relative)
        artifact = (model / relative).resolve()
        require(artifact.is_relative_to(model.resolve()), f"manifest path escapes model: {relative}")
        require(artifact.is_file() and artifact.stat().st_size == int(entry["bytes"]), f"model artifact size drift: {artifact}")
        require(sha256(artifact) == entry["sha256"], f"model artifact hash drift: {artifact}")


def main() -> int:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, solutions_path = args.root.resolve(), args.solutions.resolve()
    prereg_path, analysis_path = root / "preregistration.json", root / "analysis.json"
    for path in (prereg_path, analysis_path, root / "FRONTIER_COMPLETE"):
        require(path.is_file(), f"missing intermediate-gate artifact: {path}")
    prereg, analysis = load(prereg_path), load(analysis_path)
    require(prereg.get("schema") == "nvarc-qwen2b-checkpoint-freshid-dev10-v1", "schema drift")
    require(prereg.get("solutions_not_opened_or_hashed") is True, "prediction-first boundary drift")
    checkpoint_step = int(prereg["checkpoint_step"])
    require(checkpoint_step >= 1000 and checkpoint_step % 500 == 0, "invalid checkpoint step")
    prefix = f"checkpoint{checkpoint_step}"
    arms = (
        "original_step17800_no_id",
        f"{prefix}_continued_no_id",
        f"{prefix}_factorized_model_no_id",
        f"{prefix}_factorized_model_fresh_projected_ids",
    )
    require(tuple(prereg.get("arms", [])) == arms and len(prereg.get("task_ids", [])) == 10, "gate scope drift")
    require(
        prereg.get("fixed")
        == {"decode_batch_size":64,"decode_views":128,"lora_alpha":16,"lora_learning_rate":0.0006666666666666666,"lora_r":16,"max_new_tokens":256,"physical_batch_size":10,"prompt_learning_rate":0.01,"prompt_steps":128,"seed":42,"steps":256,"task_group_size":10,"training_views":4,"virtual_tokens":1},
        "gate recipe drift",
    )
    for receipt in prereg.get("input_hashes", {}).values():
        path = Path(receipt["path"])
        require(path.is_file() and sha256(path) == receipt["sha256"], f"gate code hash drift: {path}")
    require(any(Path(receipt["path"]).resolve() == Path(__file__).resolve() for receipt in prereg["input_hashes"].values()), "verifier is not bound by preregistration")
    for receipt in prereg.get("models", {}).values():
        model, manifest = Path(receipt["path"]), Path(receipt["manifest_path"])
        require(manifest.is_file() and sha256(manifest) == receipt["manifest_sha256"], f"model manifest drift: {manifest}")
        verify_manifest(model, manifest)
    challenge_path = Path(prereg["challenge_path"])
    require(challenge_path.is_file() and sha256(challenge_path) == prereg["challenge_sha256"], "development challenge drift")
    challenges = load(challenge_path)
    require(all(all(set(query) == {"input"} for query in challenges[task]["test"]) for task in prereg["task_ids"]), "test output found in development challenges")
    frozen: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_root = root / arm
        paths = {name: arm_root / name for name in ("config.json", "result.json", "submission.json", "prediction_audit.json")}
        require((arm_root / "COMPLETE").is_file() and not (arm_root / "FAILED").exists(), f"incomplete arm: {arm}")
        require(all(path.is_file() for path in paths.values()), f"missing arm artifact: {arm}")
        config, result, submission, audit = (load(paths[name]) for name in paths)
        require(config.get("task_ids") == prereg["task_ids"] and result.get("task_ids") == prereg["task_ids"], f"task drift: {arm}")
        require(int(result.get("steps_per_group", -1)) == 256 and int(result.get("task_group_size", -1)) == 10, f"TTT recipe drift: {arm}")
        require(int(result.get("decode_view_count", -1)) == 128 and int(result.get("decode_batch_size", -1)) == 64, f"AIRV recipe drift: {arm}")
        projected = arm.endswith("fresh_projected_ids")
        require(result.get("prompt_enabled") is projected and int(result.get("prompt_steps", -1)) == (128 if projected else 0), f"ID mode drift: {arm}")
        require(result.get("score") is None and result.get("score_receipt") is None and "solutions" not in config, f"inline label state: {arm}")
        require(audit.get("status") == "verified_prediction_only" and audit.get("score_state") is None, f"prediction audit drift: {arm}")
        for key, name in (("config_sha256","config.json"),("result_sha256","result.json"),("submission_sha256","submission.json")):
            require(audit.get(key) == sha256(paths[name]), f"artifact hash drift: {arm}/{name}")
        groups = result.get("group_reports")
        require(isinstance(groups, list) and len(groups) == 1, f"group report drift: {arm}")
        usage = groups[0].get("task_view_pair_example_counts", {})
        require(set(usage) == set(prereg["task_ids"]), f"support task coverage drift: {arm}")
        for task in prereg["task_ids"]:
            require(set(map(int, usage[task])) == set(range(4)), f"training-view drift: {arm}/{task}")
            for counts in usage[task].values():
                require(set(map(int, counts)) == set(range(4)) and all(int(value) > 0 for value in counts.values()), f"support-pair exposure drift: {arm}/{task}")
        if projected:
            require(result.get("conditioning_checkpoint_sha256") == prereg["projection_sha256"], "projection hash drift")
            require(result.get("conditioning_projection_trainable") is False and "fresh zero low-rank" in result.get("conditioning_reuse_contract", ""), "fresh-ID contract drift")
        else:
            require(int(result.get("prompt_trainable_parameters", -1)) == 0, f"no-ID arm has trainable prompt: {arm}")
        frozen[arm] = {"result": result, "submission": submission}
    require(analysis.get("status") == "complete" and analysis.get("solutions_opened_after_frontier_complete") is True, "analysis boundary drift")
    require(analysis.get("solutions_sha256") == sha256(solutions_path), "solution hash drift")
    rows = {row["arm"]: row for row in analysis.get("records", [])}
    require(set(rows) == set(arms), "analysis arm coverage drift")
    solutions, scores = load(solutions_path), {}
    for arm in arms:
        scores[arm] = score_submission(frozen[arm]["submission"], solutions, prereg["task_ids"])
        require(scores[arm] == rows[arm]["score"], f"independent score mismatch: {arm}")
    selected = min(arms, key=lambda arm: (-scores[arm]["exact_task_count"], -scores[arm]["macro_best_attempt_cell_accuracy"], float(frozen[arm]["result"]["group_reports"][0]["ttt_seconds"]), arm))
    no_id, projected = scores[f"{prefix}_continued_no_id"], scores[f"{prefix}_factorized_model_fresh_projected_ids"]
    exact_deficit = int(no_id["exact_task_count"]) - int(projected["exact_task_count"])
    cell_deficit = float(no_id["macro_best_attempt_cell_accuracy"]) - float(projected["macro_best_attempt_cell_accuracy"])
    receipt = {
        "schema":"nvarc-qwen2b-checkpoint-freshid-dev10-verification-v1","status":"verified","checkpoint_step":checkpoint_step,"selected_arm":selected,"scores":scores,
        "factorized_vs_continued_noid":{"exact_deficit":exact_deficit,"macro_cell_deficit":cell_deficit,"severe_regression_stop_signal":(exact_deficit>=2 and cell_deficit>=0.10) or cell_deficit>=0.20},
        "solutions_opened_after_predictions_frozen":True,"solutions_sha256":sha256(solutions_path),"preregistration_sha256":sha256(prereg_path),"analysis_sha256":sha256(analysis_path),
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
