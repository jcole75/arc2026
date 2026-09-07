import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_architects_lladamix_qlora_confirm20.py"
SPEC = importlib.util.spec_from_file_location("audit_architects_lladamix_qlora_confirm20", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def score(points: float, exact: list[str]):
    return {
        "official_top2_points": points,
        "exact_top2_task_ids": exact,
    }


def test_confirmation_requires_gain_without_losing_control_solve() -> None:
    decision, strict_gain, lost = MODULE.confirmation_decision(
        score(2.0, ["task_61", "task_62"]),
        score(3.0, ["task_61", "task_62", "task_63"]),
        protocol_clean=True,
    )

    assert decision == "ADVANCE_TO_ARC2_NVARC_UNION_GATE"
    assert strict_gain is True
    assert lost == []


def test_confirmation_rejects_gain_that_forgets_a_control_solve() -> None:
    decision, strict_gain, lost = MODULE.confirmation_decision(
        score(2.0, ["task_61", "task_62"]),
        score(3.0, ["task_61", "task_63", "task_64"]),
        protocol_clean=True,
    )

    assert decision == "REJECT_GLOBAL_QLORA_CONFIRMATION"
    assert strict_gain is True
    assert lost == ["task_62"]


def test_confirmation_rejects_protocol_failure() -> None:
    decision, _, _ = MODULE.confirmation_decision(
        score(2.0, ["task_61"]),
        score(3.0, ["task_61", "task_62"]),
        protocol_clean=False,
    )

    assert decision == "REJECT_GLOBAL_QLORA_CONFIRMATION"
