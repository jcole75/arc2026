from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_llada_eligible_slots_from_nvarc import build_eligible_slots  # noqa: E402
from scripts.create_nvarc_llada_missing_only_notebook import build_notebook  # noqa: E402
from scripts.run_architects_llada_kaggle_parallel import merge_submission  # noqa: E402


def test_occurrence_policy_selects_only_second_attempt() -> None:
    challenges = {
        "task": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[2]]}],
        }
    }
    slot_report = {
        "slots": {
            "task": [
                {
                    "attempt_1": {"keep": False, "reason": "copy_input"},
                    "attempt_2": {"keep": False, "reason": "low_occurrence"},
                }
            ]
        }
    }

    eligible = build_eligible_slots(
        slot_report,
        challenges,
        include_low_occurrence=True,
        only_attempt="attempt_2",
    )

    assert eligible == {"task": [{"attempt_1": False, "attempt_2": True}]}


def test_occurrence_policy_uses_frozen_llada_candidate_two() -> None:
    primary = {"task": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}
    llada = {"task": [{"attempt_1": [[3]], "attempt_2": [[4]]}]}
    eligible = {"task": [{"attempt_1": False, "attempt_2": True}]}

    merged = merge_submission(
        primary,
        llada,
        eligible,
        fixed_second_llada_attempt="attempt_2",
    )

    assert merged == {"task": [{"attempt_1": [[1]], "attempt_2": [[4]]}]}
    assert primary == {"task": [{"attempt_1": [[1]], "attempt_2": [[2]]}]}


def test_occurrence_notebook_freezes_label_free_policy() -> None:
    notebook = build_notebook(
        checkpoint=16,
        reserve_seconds=2400,
        inference_batch_size=2,
        merge_policy="occurrence-second-llada2",
    )
    phase = "".join(notebook["cells"][-1]["source"])

    assert "--include-low-occurrence" in phase
    assert '"--only-attempt", "attempt_2"' in phase
    assert '"--fixed-second-llada-attempt", "attempt_2"' in phase
    assert "min_occurrences_attempt_2=(3 if" in phase
    assert notebook["metadata"]["nvarc_llada_missing_only"]["merge_policy"] == (
        "occurrence-second-llada2"
    )
    compile(phase, "llada_phase", "exec")
