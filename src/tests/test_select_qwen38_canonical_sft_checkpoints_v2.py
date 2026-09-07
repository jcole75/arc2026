import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import select_qwen38_canonical_sft_checkpoints_v2 as selector  # noqa: E402


PLAN = ROOT / "docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_v2_20260902.json"


def verification(solved: bool) -> dict:
    return {
        "syntax_ok": True,
        "contract_ok": True,
        "demo_exact": solved,
        "solved": solved,
        "test_query_exact": [solved],
    }


def write_generation(root: Path, name: str, solved_by_sample=(1, 1), tokens=1000):
    task_ids = json.loads(PLAN.read_text())["development_panel"]["task_ids"]
    directory = root / name
    directory.mkdir(parents=True)
    rows = []
    for sample, solved_count in enumerate(solved_by_sample):
        for index, task_id in enumerate(task_ids):
            rows.append(
                {
                    "task_id": task_id,
                    "sample_index": sample,
                    "seed": 1000 * sample + index,
                    "normalized": {"verification": verification(index < solved_count)},
                }
            )
    with (directory / "scored_attempts.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    lane = selector.score_lane(rows, "normalized", len(solved_by_sample))
    (directory / "summary.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "normalized": lane,
                "generation": {
                    "completion_tokens": tokens,
                    "wall_seconds": 10.0,
                    "request_errors": 0,
                },
                "label_safety": {"test_outputs_sent_to_model": False},
            }
        )
    )


def write_round_a(root: Path, overrides=None):
    overrides = overrides or {}
    plan = json.loads(PLAN.read_text())
    for name in selector.expected_round_a(plan):
        solved, tokens = overrides.get(name, ((1, 1), 1000))
        write_generation(root, name, solved, tokens)


def digest() -> str:
    return hashlib.sha256(PLAN.read_bytes()).hexdigest()


def test_round_a_selects_one_checkpoint_per_learning_rate(tmp_path):
    overrides = {
        "generation_sft_lr1e6_step8": ((3, 3), 1500),
        "generation_sft_lr5e6_step16": ((2, 3), 1400),
        "generation_sft_lr1e5_step32": ((4, 2), 1600),
    }
    write_round_a(tmp_path, overrides)

    result = selector.select(PLAN, digest(), tmp_path, "a")

    assert len(result["selected"]) == 3
    assert {row["arm_id"] for row in result["selected"]} == {
        "sft_lr1e6",
        "sft_lr5e6",
        "sft_lr1e5",
    }
    assert {row["name"] for row in result["selected"]} == set(overrides)


def test_round_b_requires_quality_nonregression_and_token_gain(tmp_path):
    round_a = tmp_path / "a"
    round_b = tmp_path / "b"
    round_a.mkdir()
    round_b.mkdir()
    winners = [
        "generation_sft_lr1e6_step8",
        "generation_sft_lr5e6_step16",
        "generation_sft_lr1e5_step32",
    ]
    for name in [selector.BASE, *winners]:
        tokens = 1000 if name == selector.BASE else 700
        write_generation(round_a, name, (2, 2), tokens)
        write_generation(round_b, name, (2, 2), tokens)
    prior = tmp_path / "prior.json"
    prior.write_text(
        json.dumps(
            {
                "status": "complete",
                "stage": "a",
                "selection_plan_sha256": digest(),
                "selected": [{"name": name} for name in winners],
            }
        )
    )

    result = selector.select(PLAN, digest(), round_a, "b", round_b, prior)

    assert result["decision"] == "ADVANCE_TO_MATCHED_OPENCODE"
    assert len(result["selected"]) == 2
    assert all(row["completion_token_ratio"] == 0.7 for row in result["selected"])


def test_round_b_rejects_shorter_candidate_with_quality_loss(tmp_path):
    round_a = tmp_path / "a"
    round_b = tmp_path / "b"
    round_a.mkdir()
    round_b.mkdir()
    winners = [
        "generation_sft_lr1e6_step8",
        "generation_sft_lr5e6_step16",
        "generation_sft_lr1e5_step32",
    ]
    write_generation(round_a, selector.BASE, (3, 3), 1000)
    write_generation(round_b, selector.BASE, (3, 3), 1000)
    for name in winners:
        write_generation(round_a, name, (2, 2), 300)
        write_generation(round_b, name, (2, 2), 300)
    prior = tmp_path / "prior.json"
    prior.write_text(
        json.dumps(
            {
                "status": "complete",
                "stage": "a",
                "selection_plan_sha256": digest(),
                "selected": [{"name": name} for name in winners],
            }
        )
    )

    result = selector.select(PLAN, digest(), round_a, "b", round_b, prior)

    assert result["decision"] == "REJECT_COMPACT_SFT"
    assert result["selected"] == []


def test_round_a_fails_closed_on_missing_base(tmp_path):
    plan = json.loads(PLAN.read_text())
    for name in selector.candidate_grid(plan):
        write_generation(tmp_path, name)

    with pytest.raises(ValueError, match="scored directories mismatch"):
        selector.select(PLAN, digest(), tmp_path, "a")
