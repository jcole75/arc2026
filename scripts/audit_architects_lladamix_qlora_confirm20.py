#!/usr/bin/env python3
"""Independently score and seal a matched LLaDA step0/candidate confirm20."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from finalize_local_lladamix_4bit_gate import _independent_score


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def score_arm(
    *,
    root: Path,
    plan_path: Path,
    challenges: Path,
    solutions: dict[str, Any],
    runner: Path,
) -> dict[str, Any]:
    plan = load(plan_path)
    arm = str(plan["arm"])
    arm_root = root / arm
    if not (arm_root / "COMPLETE").is_file():
        raise ValueError(f"{arm} generation is not complete")
    run = load(arm_root / "run.json")
    protocol = load(arm_root / "protocol.json")
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    submission = load(arm_root / "submission_step_0.json")
    score = _independent_score(submission, solutions, task_ids)
    expected_adapter = plan["initial_adapter"]
    actual_adapter = run.get("initial_adapter")
    protocol_adapter = protocol.get("initial_adapter")
    adapter_clean = bool(
        isinstance(actual_adapter, dict)
        and isinstance(protocol_adapter, dict)
        and all(
            actual_adapter.get(key) == expected_adapter[key] and protocol_adapter.get(key) == expected_adapter[key]
            for key in (
                "path",
                "adapter_model_sha256",
                "adapter_config_sha256",
                "checkpoint_receipt_sha256",
            )
        )
    )
    hash_clean = (
        protocol.get("plan_sha256") == sha256(plan_path)
        and protocol.get("challenges_sha256") == sha256(challenges)
        and plan["runtime"]["runner_sha256"] == sha256(runner)
        and adapter_clean
    )
    label_safe = (
        protocol.get("solution_file_argument_supported") is False
        and protocol.get("test_outputs_used_for_training") is False
        and protocol.get("test_outputs_used_for_generation") is False
        and run.get("query_labels_used_for_training") is False
        and plan["label_safety"]["runner_accepts_solution_argument"] is False
    )
    wall_seconds = float(run["wall_seconds"])
    return {
        "arm": arm,
        "plan_sha256": sha256(plan_path),
        "score": score,
        "wall_seconds": wall_seconds,
        "official_top2_points_per_hour": score["official_top2_points"] / max(wall_seconds, 1e-9) * 3600.0,
        "cuda_peak_allocated_bytes": int(run["cuda_peak_allocated_bytes"]),
        "cuda_peak_reserved_bytes": int(run["cuda_peak_reserved_bytes"]),
        "hash_clean": hash_clean,
        "label_safe": label_safe,
        "adapter": actual_adapter,
        "task_ids": task_ids,
    }


def confirmation_decision(
    control_score: dict[str, Any],
    candidate_score: dict[str, Any],
    *,
    protocol_clean: bool,
) -> tuple[str, bool, list[str]]:
    lost_control_exact = sorted(set(control_score["exact_top2_task_ids"]) - set(candidate_score["exact_top2_task_ids"]))
    strict_gain = candidate_score["official_top2_points"] > control_score["official_top2_points"]
    confirmed = protocol_clean and strict_gain and not lost_control_exact
    decision = "ADVANCE_TO_ARC2_NVARC_UNION_GATE" if confirmed else "REJECT_GLOBAL_QLORA_CONFIRMATION"
    return decision, strict_gain, lost_control_exact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control-plan", type=Path, required=True)
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--panel-preflight", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args()

    plans = {"step0": load(args.control_plan), "selected": load(args.candidate_plan)}
    for name, plan in plans.items():
        if plan.get("arm") != name:
            raise SystemExit(f"arm identity drift: {name}")
    comparable_keys = ("panel", "model", "ttt", "inference", "runtime")
    if any(plans["step0"][key] != plans["selected"][key] for key in comparable_keys):
        raise SystemExit("matched confirmation plan settings drift")
    panel = load(args.panel_preflight)
    expected_tasks = [str(value) for value in panel["longest_context_first_task_ids"]]
    if plans["step0"]["panel"]["task_ids"] != expected_tasks:
        raise SystemExit("confirmation panel drift")
    if plans["step0"]["panel"]["prompt_accounting_sha256"] != sha256(args.panel_preflight):
        raise SystemExit("confirmation prompt accounting drift")
    if plans["step0"]["panel"]["challenge_sha256"] != sha256(args.challenges):
        raise SystemExit("confirmation challenge drift")

    solutions = load(args.solutions)
    try:
        control = score_arm(
            root=args.root,
            plan_path=args.control_plan,
            challenges=args.challenges,
            solutions=solutions,
            runner=args.runner,
        )
        candidate = score_arm(
            root=args.root,
            plan_path=args.candidate_plan,
            challenges=args.challenges,
            solutions=solutions,
            runner=args.runner,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    control_score = control["score"]
    candidate_score = candidate["score"]
    clean = all(row["hash_clean"] and row["label_safe"] for row in (control, candidate))
    decision, strict_gain, lost_control_exact = confirmation_decision(
        control_score,
        candidate_score,
        protocol_clean=clean,
    )
    audit = {
        "status": "AUDITED",
        "panel_role": "untouched ARC-1.5 Hard confirmation",
        "unbiased_arc2_estimate": False,
        "control": control,
        "candidate": candidate,
        "official_top2_delta": candidate_score["official_top2_points"] - control_score["official_top2_points"],
        "exact_top2_delta": len(candidate_score["exact_top2_task_ids"]) - len(control_score["exact_top2_task_ids"]),
        "query_hits_top2_delta": candidate_score["query_hits_top2"] - control_score["query_hits_top2"],
        "lost_control_exact_task_ids": lost_control_exact,
        "strict_confirmation_gain": strict_gain,
        "protocol_clean": clean,
        "decision": decision,
        "promotion_approved": False,
        "promotion_blocker": "matched ARC2 NVARC-union evidence is still required",
        "hashes": {
            "panel_preflight_sha256": sha256(args.panel_preflight),
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "runner_sha256": sha256(args.runner),
        },
    }
    atomic_json(args.root / "AUDIT.json", audit)
    files = sorted(
        path for path in args.root.rglob("*") if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
    )
    (args.root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256(path)}  {path.relative_to(args.root)}" for path in files) + "\n",
        encoding="utf-8",
    )
    (args.root / "AUDIT_COMPLETE").write_text(sha256(args.root / "AUDIT.json") + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "official_top2_delta": audit["official_top2_delta"],
                "lost_control_exact_task_ids": lost_control_exact,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
