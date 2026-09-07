import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_qwen38_opencode_commit_rescue_gate8 as audit  # noqa: E402


PANEL = ROOT / "docs/experiments/qwen38_opencode_commit_rescue_gate8_panel_20260902.json"
EFFICIENCY = ROOT / "eval_out/qwen38_opencode_state_action_efficiency_shortest30_v1_20260902/report.json"
CHALLENGES = ROOT / "data/arc-agi-2_evaluation_challenges.json"


def visible_cells(task: dict) -> int:
    return sum(
        len(row)
        for group in ("train", "test")
        for pair in task[group]
        for row in pair["input"]
    ) + sum(len(row) for pair in task["train"] for row in pair["output"])


def compact_chars(task: dict) -> int:
    return len(json.dumps(task, separators=(",", ":")))


def test_real_panel_is_derived_without_solution_labels():
    panel = audit.load(PANEL)
    report = audit.load(EFFICIENCY)
    challenges = audit.load(CHALLENGES)
    late = [
        row["task_id"]
        for row in report["tasks"]
        if row["ever_training_passed"] and row["first_mutation_turn"] > 6
    ]
    never = [row["task_id"] for row in report["tasks"] if not row["ever_mutated"]]
    never.sort(
        key=lambda task_id: (
            visible_cells(challenges[task_id]),
            compact_chars(challenges[task_id]),
            task_id,
        )
    )
    selected = set(late + never[:5])

    assert panel["selection"]["query_or_test_labels_used"] is False
    assert set(panel["task_ids"]) == selected
    assert sum(len(challenges[task_id]["test"]) for task_id in selected) == 10


def passing_stage() -> dict:
    digest = "a" * 64
    return {
        "name": "solver",
        "model_result": {
            "usage": {"output_tokens": 100},
            "stop_reason": "validated_watch",
            "training_snapshot_journal": [
                {"passed": True, "solver_sha256": digest}
            ],
            "verified_solver_escrow": {
                "sha256": digest,
                "training_only_verified": True,
                "mode": "0444",
            },
            "escrow_matches_workspace_at_stage_end": True,
            "workspace_restored_from_escrow": False,
        },
    }


def payload(*, unmodified_steps: int, rescue_steps: int) -> dict:
    return {
        "metadata": {
            "max_unmodified_solver_steps": unmodified_steps,
            "no_write_rescue_max_steps": rescue_steps,
            "concurrency": 8,
            "context_size": 65536,
            "output_limit": 32768,
            "stop_on_training_pass": True,
            "prompt_only_test_inputs": True,
            "single_code_only": True,
            "code_only_phase2_prompt": True,
            "sandbox_network_mode": "isolated",
        },
        "records": [
            {
                "task_id": "task",
                "test_index": 0,
                "attempt_1": [[1]],
                "attempt_2": [[0]],
                "error": None,
                "seconds": 10.0,
                "no_write_rescue_ran": True,
                "protected_fixture_mutations": [],
                "audit": {
                    "protocol_clean": True,
                    "sandbox_network_mode": "isolated",
                },
                "stages": [passing_stage()],
            }
        ],
    }


def test_score_arm_accepts_matching_escrow_and_settings():
    result = audit.score_arm(
        payload(unmodified_steps=4, rescue_steps=10),
        {"task": [[[1]]]},
        ["task"],
        timing={"wall_seconds": 12.0},
        expected_unmodified_steps=4,
        expected_rescue_steps=10,
    )

    assert result["official_top2_points"] == 1.0
    assert result["exact_top2_tasks"] == 1
    assert result["aggregate_output_tokens"] == 100
    assert result["training_pass_stop_stages"] == 1
    assert result["protocol_clean"] is True


def test_stage_audit_rejects_validated_stop_without_matching_escrow():
    stage = passing_stage()
    stage["model_result"]["verified_solver_escrow"]["sha256"] = "b" * 64

    failures = audit.audit_stage_escrow(stage)

    assert failures == ["solver: escrow hash does not match last pass"]
