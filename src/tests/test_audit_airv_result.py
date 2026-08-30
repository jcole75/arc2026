from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "audit_airv_result", ROOT / "scripts" / "audit_airv_result.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_vote_top2_stable_count_then_first_seen() -> None:
    a = [[1]]
    b = [[2]]
    first, second, info = MODULE.vote_top2([a, b, b, a, b])
    assert first == b
    assert second == a
    assert info["attempt_1_votes"] == 3
    assert info["attempt_2_votes"] == 2


def test_audit_recomputes_airv_and_task_macro(tmp_path: Path) -> None:
    challenge = {
        "taska": {"train": [], "test": [{"input": [[0]]}, {"input": [[1]]}]}
    }
    solution = {"taska": [[[2]], [[3]]]}
    views = ["identity", "rot90"]

    records = []
    for test_index, gold in enumerate(solution["taska"]):
        first = gold if test_index == 0 else [[9]]
        airv_views = []
        for view in views:
            airv_views.append(
                {
                    "task_id": "taska",
                    "test_index": test_index,
                    "view": view,
                    "canonical_att1": first,
                    "canonical_att2": first,
                    "seconds": 1.0,
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                    },
                    "error": None,
                    "tool_trace": [],
                    "filesystem_sandboxed": True,
                }
            )
        attempt_1, attempt_2, voting = MODULE.vote_top2([first, first])
        top2 = test_index == 0
        records.append(
            {
                "task_id": "taska",
                "test_index": test_index,
                "gold": gold,
                "airv_views": airv_views,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                "voting_info": voting,
                "top1_correct": top2,
                "top2_correct": top2,
                "correct": top2,
                "consensus_votes": 2,
                "consensus_accepted": True,
                "seconds": 2.0,
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 6,
                    "total_tokens": 10,
                },
            }
        )

    result = {
        "summary": {
            "mode": "nested_airv",
            "task_ids": ["taska"],
            "outer_views": views,
            "consensus_min_votes": 2,
            "consensus_queries_accepted": 2,
            "defer_solutions_until_scoring": True,
            "filesystem_sandboxed": True,
            "tasks": 1,
            "queries": 2,
            "task_exact": 0,
            "task_exact_top1": 0,
            "query_exact": 1,
            "query_exact_top1": 1,
            "elapsed_s": 3.0,
        },
        "records": records,
    }
    result_path = tmp_path / "result.json"
    challenges_path = tmp_path / "challenges.json"
    solutions_path = tmp_path / "solutions.json"
    result_path.write_text(json.dumps(result))
    challenges_path.write_text(json.dumps(challenge))
    solutions_path.write_text(json.dumps(solution))

    args = argparse.Namespace(
        result=result_path,
        challenges=challenges_path,
        solutions=solutions_path,
        expected_task_ids="taska",
        expected_views=",".join(views),
        expected_consensus_min_votes=2,
        scratch_root=None,
        require_filesystem_sandboxed=True,
        fail_on_forbidden_access=True,
        output=None,
    )
    report = MODULE.audit(args)
    assert report["ok"], report["issues"]
    assert report["scores"]["official_task_macro_points"] == 0.5
    assert report["protocol"]["strict_no_test_execution"] is False


def test_audit_rejects_tampered_vote(tmp_path: Path) -> None:
    challenge = {"taska": {"train": [], "test": [{"input": [[0]]}]}}
    solution = {"taska": [[[2]]]}
    voting = {
        "vote_counts": {"[[2]]": 1},
        "unique_candidates": 1,
        "total_valid_views": 1,
        "attempt_1_votes": 1,
        "attempt_2_votes": 1,
    }
    result = {
        "summary": {
            "mode": "nested_airv",
            "task_ids": ["taska"],
            "outer_views": ["identity"],
            "consensus_min_votes": 1,
            "consensus_queries_accepted": 1,
            "defer_solutions_until_scoring": True,
            "tasks": 1,
            "queries": 1,
            "task_exact": 1,
            "task_exact_top1": 1,
            "query_exact": 1,
            "query_exact_top1": 1,
        },
        "records": [
            {
                "task_id": "taska",
                "test_index": 0,
                "gold": [[2]],
                "airv_views": [
                    {
                        "task_id": "taska",
                        "test_index": 0,
                        "view": "identity",
                        "canonical_att1": [[2]],
                        "canonical_att2": [[2]],
                        "seconds": 1.0,
                        "usage": {},
                        "error": None,
                        "tool_trace": [],
                    }
                ],
                "attempt_1": [[9]],
                "attempt_2": [[2]],
                "voting_info": voting,
                "top1_correct": True,
                "top2_correct": True,
                "correct": True,
                "consensus_votes": 1,
                "consensus_accepted": True,
                "seconds": 1.0,
                "usage": {},
            }
        ],
    }
    paths = {}
    for name, data in (("result", result), ("challenges", challenge), ("solutions", solution)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        paths[name] = path
    args = argparse.Namespace(
        result=paths["result"],
        challenges=paths["challenges"],
        solutions=paths["solutions"],
        expected_task_ids="taska",
        expected_views="identity",
        expected_consensus_min_votes=1,
        scratch_root=None,
        require_filesystem_sandboxed=False,
        fail_on_forbidden_access=False,
        output=None,
    )
    report = MODULE.audit(args)
    assert not report["ok"]
    assert any("attempt_1 mismatch" in issue for issue in report["issues"])
