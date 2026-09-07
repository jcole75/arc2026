import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import select_qwen38_canonical_sft_checkpoints as selector  # noqa: E402


PLAN = ROOT / "docs/experiments/qwen38_canonical_sft_checkpoint_selection_plan_20260902.json"


def summary(points, exact, hits, tokens, executable=6, errors=0):
    return {
        "normalized": {
            "attempts": 6,
            "rates": {"contract_ok": executable / 6},
            "solve_at_k": {
                "1": {
                    "official_task_macro_points": points,
                    "exact_tasks": exact,
                    "query_hits": hits,
                },
                "4": {
                    "official_task_macro_points": points,
                    "exact_tasks": exact,
                    "query_hits": hits,
                },
            },
        },
        "generation": {
            "completion_tokens": tokens,
            "wall_seconds": 10.0,
            "request_errors": errors,
        },
    }


def write_scores(root, candidates, overrides=None):
    overrides = overrides or {}
    for index, (arm, checkpoint) in enumerate(sorted(candidates)):
        directory = root / f"generation_{arm}_step{checkpoint}"
        directory.mkdir(parents=True)
        payload = overrides.get((arm, checkpoint), summary(1.0, 1, 1, 1000 + index))
        (directory / "summary.json").write_text(json.dumps(payload))


def test_stage_a_selects_official_quality_before_tokens(tmp_path):
    plan = json.loads(PLAN.read_text())
    grid = selector.candidate_grid(plan)
    best = ("sft_lr5e6", 8)
    short_but_weaker = ("sft_lr1e5", 4)
    overrides = {
        best: summary(2.0, 2, 2, 1500),
        short_but_weaker: summary(1.5, 1, 2, 100),
    }
    write_scores(tmp_path, grid, overrides)
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()

    result = selector.select(PLAN, digest, tmp_path, "a", None)

    assert len(result["selected"]) == 4
    assert result["selected"][0]["arm_id"] == best[0]
    assert result["selected"][0]["checkpoint"] == best[1]
    assert result["promotion"] is False


def test_stage_b_requires_exact_stage_a_subset(tmp_path):
    chosen = [("sft_lr1e6", 4), ("sft_lr5e6", 8)]
    write_scores(tmp_path, chosen)
    prior = tmp_path.parent / "stage_a.json"
    prior.write_text(
        json.dumps(
            {
                "status": "complete",
                "stage": "a",
                "selected": [
                    {"arm_id": arm, "checkpoint": checkpoint}
                    for arm, checkpoint in chosen
                ],
            }
        )
    )
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()

    result = selector.select(PLAN, digest, tmp_path, "b", prior)

    assert len(result["selected"]) == 2
    assert result["solve_k"] == 4


def test_selection_fails_closed_on_missing_candidate(tmp_path):
    plan = json.loads(PLAN.read_text())
    grid = selector.candidate_grid(plan)
    write_scores(tmp_path, sorted(grid)[:-1])
    digest = hashlib.sha256(PLAN.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="missing scored candidates"):
        selector.select(PLAN, digest, tmp_path, "a", None)
