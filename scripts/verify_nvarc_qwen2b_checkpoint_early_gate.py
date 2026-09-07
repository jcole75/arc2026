#!/usr/bin/env python3
"""Independently verify one intermediate continued-pretraining compute-safety gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from analyze_nvarc_qwen2b_groupwise_frontier import score_submission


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


def stop_decision(no_id: dict[str, Any], factorized: dict[str, Any]) -> tuple[bool, int, float]:
    exact_gap = int(no_id["exact_task_count"]) - int(factorized["exact_task_count"])
    cell_gap = float(no_id["macro_best_attempt_cell_accuracy"]) - float(factorized["macro_best_attempt_cell_accuracy"])
    return (exact_gap >= 2 and cell_gap >= 0.10) or cell_gap >= 0.20, exact_gap, cell_gap


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_prediction_artifacts(arm_root: Path) -> dict[str, Any]:
    for name in ("COMPLETE", "config.json", "result.json", "submission.json"):
        require((arm_root / name).is_file(), f"missing {arm_root.name}/{name}")
    require(not (arm_root / "FAILED").exists(), f"failed prediction arm: {arm_root.name}")
    result = load(arm_root / "result.json")
    require(result.get("score") is None and result.get("score_receipt") is None, f"inline score: {arm_root.name}")
    require(result.get("submission_sha256") == sha256(arm_root / "submission.json"), f"submission hash drift: {arm_root.name}")
    return {"result": result, "submission": load(arm_root / "submission.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--retention-solutions", type=Path, required=True)
    parser.add_argument("--panel-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gate, repo = args.gate.resolve(), args.repo.resolve()
    retention_solutions_path = args.retention_solutions.resolve()
    panel_receipt_path = args.panel_receipt.resolve()
    panel_verification_path = panel_receipt_path.with_name("panel_verification.json")
    prereg_path, analysis_path, decision_path = gate / "preregistration.json", gate / "analysis.json", gate / "decision.json"
    for path in (prereg_path, analysis_path, decision_path, gate / "FRONTIER_COMPLETE"):
        require(path.is_file(), f"required artifact missing: {path}")
    prereg, analysis, decision = load(prereg_path), load(analysis_path), load(decision_path)
    require(prereg.get("schema") == "nvarc-qwen2b-checkpoint-early-gate-v4", "preregistration schema drift")
    require(
        prereg.get("excluded_holdout30_policy")
        == "reserved exclusively for final task-local TTT using every provided support pair, fresh test-task IDs, and input-board-only AIRV decoding",
        "excluded holdout30 policy drift",
    )
    require(prereg.get("solutions_not_opened_or_hashed") is True, "label boundary drift")
    expected_inputs = {
        "EVALUATOR": repo / "nvarc_qwen_task_aug_embedding_lora_ttt.py",
        "ANALYZER": repo / "analyze_nvarc_task_id_batch_frontier.py",
        "RUNNER": repo / "run_gh200_nvarc_qwen2b_taskid_long_continue.sh",
        "TRAINER": repo / "train_nvarc_qwen2b_taskid_continue.py",
    }
    require(set(prereg["input_hashes"]) == set(expected_inputs), "input hash coverage drift")
    for key, path in expected_inputs.items():
        require(prereg["input_hashes"][key] == sha256(path), f"frozen input drift: {key}")
    require(prereg.get("gate_verifier_sha256") == sha256(Path(__file__).resolve()), "gate verifier hash drift")
    step = int(prereg["checkpoint_step"])
    retention_task_ids = prereg["retention_task_ids"]
    require(step in {500, 1000, 2000} and len(retention_task_ids) == 10, "gate scope drift")
    retention_challenges = panel_receipt_path.parent / "seen_task_heldout_pair_challenges.json"
    require(prereg.get("retention_challenge_sha256") == sha256(retention_challenges), "retention challenge hash drift")
    require(prereg.get("panel_receipt_sha256") == sha256(panel_receipt_path), "panel receipt hash drift")
    panel = load(panel_receipt_path)
    panel_verification = load(panel_verification_path)
    require(panel.get("status") == "complete" and panel.get("task_count") == 10, "panel incomplete")
    require(panel.get("seen_by_step") == 500 and panel.get("audit_through_step") == 2000, "panel horizon drift")
    require(panel.get("challenge_sha256") == sha256(retention_challenges), "panel challenge hash drift")
    require(panel.get("solution_sha256") == sha256(retention_solutions_path), "panel solution hash drift")
    require(all(row.get("heldout_exact_pair_selected_through_audit") is False for row in panel["selections"]), "heldout-pair proof drift")
    require(sorted(row["task_id"] for row in panel["selections"]) == sorted(retention_task_ids), "panel task IDs drift")
    require(panel_verification.get("status") == "verified", "panel replay verification incomplete")
    require(panel_verification.get("task_count") == 10, "panel replay task count drift")
    require(panel_verification.get("sampled_pair_count_replayed") == 256000, "panel replay sample count drift")
    require(panel_verification.get("all_heldout_pairs_absent_from_sampled_stream") is True, "panel replay heldout proof drift")
    require(panel_verification.get("challenge_sha256") == sha256(retention_challenges), "panel replay challenge hash drift")
    require(panel_verification.get("panel_receipt_sha256") == sha256(panel_receipt_path), "panel replay receipt hash drift")
    long_root = gate.parent.parent
    for mode, key in (("none", "no_id_checkpoint_manifest_sha256"), ("factorized", "factorized_checkpoint_manifest_sha256")):
        manifest = long_root / f"train/{mode}/checkpoint-step-{step:08d}/SHA256_MANIFEST.json"
        require(manifest.is_file() and prereg.get(key) == sha256(manifest), f"checkpoint manifest drift: {mode}")
    conditioning_path = long_root / f"train/factorized/checkpoint-step-{step:08d}/conditioning.pt"
    require(conditioning_path.is_file(), "factorized conditioning state is missing")
    import torch

    conditioning = torch.load(conditioning_path, map_location="cpu", weights_only=True)
    require(set(conditioning) == {"family.weight", "augmentation.weight", "projection.weight"}, "conditioning state keys drift")
    conditioning_stats = {}
    for name, tensor in conditioning.items():
        require(isinstance(tensor, torch.Tensor) and tensor.ndim == 2, f"invalid conditioning tensor: {name}")
        conditioning_stats[name] = {
            "shape": list(tensor.shape),
            "l2_norm": float(torch.linalg.vector_norm(tensor.float()).item()),
            "nonzero_rows": int(torch.count_nonzero(torch.count_nonzero(tensor, dim=1)).item()),
        }
    require(analysis.get("prediction_only_required") is True and analysis.get("solutions_opened_after_frontier_complete") is True, "retention analysis boundary drift")
    require(analysis.get("solutions_sha256") == sha256(retention_solutions_path), "retention solutions hash drift")
    retention_solutions = load(retention_solutions_path)
    retention_names = {"continued_no_id_checkpoint_no_support", "continued_factorized_checkpoint_no_support"}
    rows = {row["arm"]: row for row in analysis["arms"]}
    require(set(rows) == retention_names, "retention arm coverage drift")
    retention_scores = {}
    for arm in retention_names:
        artifact = verify_prediction_artifacts(gate / arm)
        require(artifact["result"]["task_ids"] == retention_task_ids, f"retention task drift: {arm}")
        require(sum(int(row["optimizer_steps"]) for row in artifact["result"]["task_reports"]) == 0, f"nonzero retention updates: {arm}")
        require(sum(int(row["support_examples_consumed"]) for row in artifact["result"]["task_reports"]) == 0, f"retention support consumed: {arm}")
        score = score_submission(artifact["submission"], retention_solutions, retention_task_ids)
        analyzed = rows[arm]
        require(score["exact_task_count"] == analyzed["exact_task_count"], f"retention exact mismatch: {arm}")
        require(score["macro_best_attempt_cell_accuracy"] == analyzed["macro_best_attempt_cell_accuracy"], f"retention cell mismatch: {arm}")
        retention_scores[arm] = score
    stop, exact_gap, cell_gap = stop_decision(retention_scores["continued_no_id_checkpoint_no_support"], retention_scores["continued_factorized_checkpoint_no_support"])
    require(decision.get("status") == ("stop" if stop else "continue"), "retention decision drift")
    require(decision.get("exact_deficit") == exact_gap and decision.get("macro_cell_deficit") == cell_gap, "retention deficit drift")
    require(decision.get("analysis_sha256") == sha256(analysis_path), "retention analysis hash drift")

    verification = {
        "schema": "nvarc-qwen2b-checkpoint-early-gate-verification-v1",
        "status": "verified",
        "checkpoint_step": step,
        "gate_decision": "stop" if stop else "continue",
        "retention_scores": retention_scores,
        "excluded_holdout30_used": False,
        "conditioning_stats": conditioning_stats,
        "conditioning_sha256": sha256(conditioning_path),
        "preregistration_sha256": sha256(prereg_path),
        "retention_analysis_sha256": sha256(analysis_path),
        "retention_decision_sha256": sha256(decision_path),
        "retention_solutions_sha256": sha256(retention_solutions_path),
        "panel_receipt_sha256": sha256(panel_receipt_path),
        "panel_verification_sha256": sha256(panel_verification_path),
        "solutions_opened_after_predictions_frozen": True,
    }
    atomic_json(args.output.resolve(), verification)
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
