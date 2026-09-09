import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/qwen38_27b_hard_training_teacher_v1_20260907"


def visible_cells(task: dict) -> int:
    return sum(
        len(row["input"]) * len(row["input"][0])
        + (len(row["output"]) * len(row["output"][0]) if "output" in row else 0)
        for part in ("train", "test") for row in task[part]
    )


def test_hard_teacher_panel_is_label_free_disjoint_and_reproducible() -> None:
    source = json.loads((ROOT / "data/arc-agi-2_training_challenges.json").read_text())
    challenges = json.loads((BUNDLE / "data/challenges.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())
    prior = set(split["excluded_prior_teacher_ids"])
    validation = set(split["excluded_validation16_ids"])
    eligible = set(source) - prior - validation
    expected = sorted(eligible, key=lambda task_id: (-visible_cells(source[task_id]), task_id))[:256]

    assert split["task_ids"] == expected
    assert list(challenges) == sorted(expected)
    assert len(challenges) == 256
    assert not set(challenges) & prior
    assert not set(challenges) & validation
    assert split["selection_uses_query_answers"] is False
    assert split["selection_uses_model_scores"] is False
    assert all(set(query) == {"input"} for task in challenges.values() for query in task["test"])
    assert not list(BUNDLE.rglob("*solutions*"))


def test_hard_teacher_panel_checksums_and_frozen_status() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    assert plan["status"] == "panel_frozen_not_queued"
    assert plan["label_safety"]["public_evaluation_tasks_present"] is False
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == expected
