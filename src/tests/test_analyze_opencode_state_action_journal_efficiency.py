from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_opencode_state_action_journal_efficiency as analysis  # noqa: E402


def make_turn(
    turn: int,
    *,
    actions: int,
    mutations: int,
    passed: bool | None,
    output_tokens: int,
) -> dict:
    state_after = None
    if passed is not None:
        state_after = {"verifier": {"passed": passed}}
    return {
        "stage_index": 0,
        "timestamp_ms": turn,
        "event_index": turn,
        "completed_actions": actions,
        "solver_mutations": mutations,
        "state_after": state_after,
        "tokens": {
            "input_tokens": output_tokens * 2,
            "output_tokens": output_tokens,
        },
    }


def test_task_summary_separates_pre_mutation_and_post_pass_tokens():
    rows = [
        make_turn(1, actions=0, mutations=0, passed=None, output_tokens=100),
        make_turn(2, actions=1, mutations=0, passed=False, output_tokens=50),
        make_turn(3, actions=1, mutations=1, passed=True, output_tokens=20),
        make_turn(4, actions=0, mutations=0, passed=True, output_tokens=10),
    ]

    result = analysis.task_summary("task", rows)

    assert result["first_mutation_turn"] == 3
    assert result["first_training_pass_turn"] == 3
    assert result["output_tokens_before_first_mutation"] == 150
    assert result["output_tokens_after_first_training_pass"] == 10
    assert result["turns_without_actions"] == 2


def test_threshold_rows_reports_quality_at_risk_from_early_abort():
    tasks = [
        {
            "turns": 8,
            "ever_mutated": True,
            "ever_training_passed": True,
            "first_mutation_turn": 5,
        },
        {
            "turns": 8,
            "ever_mutated": True,
            "ever_training_passed": True,
            "first_mutation_turn": 8,
        },
        {
            "turns": 8,
            "ever_mutated": False,
            "ever_training_passed": False,
            "first_mutation_turn": None,
        },
    ]

    result = analysis.threshold_rows(tasks)

    assert result[5 - 1]["training_pass_recall"] == 0.5
    assert result[8 - 1]["training_pass_recall"] == 1.0
