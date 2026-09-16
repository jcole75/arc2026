from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_opencode_public_live import score_public_checkpoint  # noqa: E402


def _dynamic_functions(*names):
    generator_path = Path(__file__).resolve().parents[1] / "scripts" / "create_opencode_kaggle_l4_solver3_submission_20260909.py"
    generator_tree = ast.parse(generator_path.read_text(encoding="utf-8"))
    dynamic_node = next(
        node.value
        for node in generator_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DYNAMIC_RUNTIME" for target in node.targets)
    )
    dynamic = ast.literal_eval(dynamic_node)
    tree = ast.parse(dynamic)
    return [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in set(names)
    ]


def _panel():
    return {
        "a": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[0]]}, {"input": [[1]]}],
        },
        "b": {"train": [], "test": [{"input": [[0]]}]},
    }


def _records(*rows):
    return {"metadata": {"checkpoint_sequence": len(rows)}, "records": list(rows)}


def test_multiquery_two_attempt_score_is_task_weighted_and_error_does_not_rewrite_guess():
    panel = _panel()
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    submission = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[9]], "attempt_2": [[2]]},
        ],
        "b": [{"attempt_1": [[3]], "attempt_2": [[8]]}],
    }
    records = _records(
        {"task_id": "a", "test_index": 0},
        {"task_id": "a", "test_index": 1},
        {"task_id": "b", "test_index": 0, "error": "worker warning"},
    )

    score = score_public_checkpoint(
        panel=panel,
        solutions=solutions,
        submission=submission,
        records=records,
        started_unix=100.0,
        observed_unix=145.0,
    )

    # Task a contributes 1/2 top-1 and 2/2 top-2; task b contributes one
    # correct attempt despite its provenance warning.  The official rate is
    # the mean of task points, with the full two-task denominator.
    assert score["official_top1_points"] == pytest.approx(1.5)
    assert score["official_top2_points"] == pytest.approx(2.0)
    assert score["official_top1_rate"] == pytest.approx(0.75)
    assert score["official_top2_rate"] == pytest.approx(1.0)
    assert score["task_scores"][1]["status"] == "complete"
    assert score["task_scores"][1]["top1_hits"] == 1
    assert score["timing"]["startup_inclusive_elapsed_seconds"] == pytest.approx(45.0)


def test_missing_rows_receive_zero_with_full_panel_denominator():
    panel = _panel()
    score = score_public_checkpoint(
        panel=panel,
        solutions={"a": [[[1]], [[2]]], "b": [[[3]]]},
        submission={"a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]},
        records=_records({"task_id": "a", "test_index": 0}),
        started_unix=10.0,
        observed_unix=20.0,
    )

    assert score["official_top1_points"] == pytest.approx(0.5)
    assert score["official_top2_points"] == pytest.approx(0.5)
    assert score["official_top1_rate"] == pytest.approx(0.25)
    assert score["official_top2_rate"] == pytest.approx(0.25)
    assert score["task_scores"][0]["status"] == "partial"
    assert score["task_scores"][1]["status"] == "missing"
    assert score["task_scores"][1]["missing_query_indices"] == [0]


def test_no_records_still_scores_exact_serialized_candidate_and_reports_pending_coverage():
    panel = {"a": {"train": [], "test": [{"input": [[0]]}]}}
    score = score_public_checkpoint(
        panel=panel,
        solutions={"a": [[[0]]]},
        # [[0]] is a valid serialized ARC candidate.  A missing records
        # sidecar does not permit the scorer to rewrite it into zero.
        submission={"a": [{"attempt_1": [[0]], "attempt_2": [[9]]}]},
        records=None,
        started_unix=10.0,
        observed_unix=12.5,
    )

    assert score["official_top1_points"] == pytest.approx(1.0)
    assert score["official_top2_points"] == pytest.approx(1.0)
    assert score["task_scores"][0]["status"] == "complete"
    assert score["timing"]["startup_inclusive_elapsed_seconds"] == pytest.approx(2.5)


def test_each_checkpoint_is_scored_independently_without_oracle_union():
    panel = {
        "a": {"train": [], "test": [{"input": [[0]]}]},
        "b": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"a": [[[1]]], "b": [[[2]]]}
    first = score_public_checkpoint(
        panel=panel,
        solutions=solutions,
        submission={"a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]},
        records=_records({"task_id": "a", "test_index": 0}),
        started_unix=0.0,
        observed_unix=1.0,
    )
    second = score_public_checkpoint(
        panel=panel,
        solutions=solutions,
        submission={"b": [{"attempt_1": [[2]], "attempt_2": [[0]]}]},
        records=_records({"task_id": "b", "test_index": 0}),
        started_unix=0.0,
        observed_unix=2.0,
    )

    assert first["official_top1_points"] == pytest.approx(1.0)
    assert second["official_top1_points"] == pytest.approx(1.0)
    assert first["official_top1_rate"] == pytest.approx(0.5)
    assert second["official_top1_rate"] == pytest.approx(0.5)
    assert first["selection"].find("oracle union") >= 0


def test_public_scorer_rejects_test_labels_and_solution_mismatch():
    panel = _panel()
    panel["a"]["test"][0]["output"] = [[1]]
    with pytest.raises(ValueError, match="label"):
        score_public_checkpoint(
            panel=panel,
            solutions={"a": [[[1]], [[2]]], "b": [[[3]]]},
            submission={},
            records=None,
            started_unix=0.0,
            observed_unix=1.0,
        )

    with pytest.raises(ValueError, match="exactly the public task IDs"):
        score_public_checkpoint(
            panel=_panel(),
            solutions={"a": [[[1]], [[2]]]},
            submission={},
            records=None,
            started_unix=0.0,
            observed_unix=1.0,
        )


def test_generator_has_strict_split_gate_and_public_score_process_boundary():
    source_path = Path(__file__).resolve().parents[1] / "scripts" / "create_opencode_kaggle_l4_solver3_submission_20260909.py"
    generator = source_path.read_text(encoding="utf-8")
    assert "unknown KAGGLE_IS_COMPETITION_RERUN value; failing closed" in generator
    assert "_competition_file(COMPETITION_MODE)" in generator
    assert "_prepare_public_score_context" in generator
    assert "arc-agi_evaluation_solutions.json" in generator
    assert "never probes solution files" in generator
    assert 'sys.executable, "-I", "-c", PUBLIC_SCORE_WORKER_SOURCE' in generator
    assert '"workspace_scope": "outside all PRoot solver scratch directories"' in generator
    ast.parse(generator)
    assert '"hidden_max_seconds": 43200.0, "visible_max_seconds": 1800.0' in generator


def test_unknown_split_gate_fails_closed():
    source_path = Path(__file__).resolve().parents[1] / "scripts" / "create_opencode_kaggle_l4_solver3_submission_20260909.py"
    generator = source_path.read_text(encoding="utf-8")
    tree = ast.parse(generator)
    dynamic = ast.literal_eval(next(node.value for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "DYNAMIC_RUNTIME" for target in node.targets
    )))
    dynamic_tree = ast.parse(dynamic)
    function = next(node for node in dynamic_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_competition_mode_from_value")
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "split_gate", "exec"), namespace)
    assert namespace["_competition_mode_from_value"]("false") == "visible_evaluation"
    assert namespace["_competition_mode_from_value"]("true") == "hidden_test"
    with pytest.raises(RuntimeError, match="failing closed"):
        namespace["_competition_mode_from_value"]("maybe")


def test_identical_submission_with_new_bound_checkpoint_is_observed_again(tmp_path, capsys):
    # Exercise the generated observer in hidden mode with the scorer disabled.
    # A failed task can add a records checkpoint while leaving the serialized
    # full-shape submission unchanged; deduplication must retain that event.
    work = tmp_path / "work"
    phase = work / "competition"
    phase.mkdir(parents=True)
    submission = {"a": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    submission_path = phase / "submission.json"
    submission_path.write_bytes(canonical + b"\n")

    clock = {"value": 100.0}

    def now():
        clock["value"] += 1.0
        return clock["value"]

    namespace = {
        "Path": Path,
        "json": json,
        "hashlib": hashlib,
        "os": __import__("os"),
        "WORK": work,
        "STARTED": 100.0,
        "PUBLIC_SCORE_CONTEXT": None,
        "COMPETITION_MODE": "hidden_test",
        "HIDDEN_RERUN": True,
        "LAST_OBSERVED_CHECKPOINT_ID": None,
        "now": now,
        "STATE": {
            "public_scorer": {
                "available": False,
                "public_scorer_query_labels_read": False,
            }
        },
    }
    # Execute dependency functions in source order, then the observer.
    for function in _dynamic_functions(
        "_immutable_write_bytes", "_read_bound_records", "_append_observation",
        "_observation_seen", "_write_score_curve", "_score_checkpoint_isolated",
        "_observe_submission",
    ):
        exec(compile(ast.Module(body=[function], type_ignores=[]), "observer", "exec"), namespace)

    def write_records(sequence, observed):
        records = {
            "metadata": {
                "checkpoint_sequence": sequence,
                "last_checkpoint_unix": observed,
                "last_checkpoint_record_count": sequence,
                "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
            },
            "records": [{"task_id": "a", "test_index": 0, "error": "failed"}],
        }
        (phase / "records.json").write_text(json.dumps(records, sort_keys=True) + "\n")

    write_records(1, 105.0)
    first = namespace["_observe_submission"](submission, submission_path)
    write_records(2, 115.0)
    second = namespace["_observe_submission"](submission, submission_path)

    assert first["checkpoint_id"] != second["checkpoint_id"]
    observations = (work / "score_observations" / "observations.jsonl").read_text().splitlines()
    assert len(observations) == 2
    assert [json.loads(row)["checkpoint_sequence"] for row in observations] == [1, 2]
    assert all(json.loads(row)["score_status"] == "unavailable_labels_absent" for row in observations)
    assert "ARC_SUBMISSION_OBSERVATION" in capsys.readouterr().out


def test_generated_observer_runs_real_isolated_public_scorer_and_writes_curve(tmp_path, capsys):
    panel = {
        "a": {"train": [], "test": [{"input": [[0]]}, {"input": [[1]]}]},
        "b": {"train": [], "test": [{"input": [[0]]}]},
    }
    solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
    challenge_path = tmp_path / "arc-agi_evaluation_challenges.json"
    challenge_path.write_text(json.dumps(panel) + "\n")
    (tmp_path / "arc-agi_evaluation_solutions.json").write_text(json.dumps(solutions) + "\n")
    work = tmp_path / "run"
    phase = work / "competition"
    phase.mkdir(parents=True)
    submission = {
        "a": [
            {"attempt_1": [[1]], "attempt_2": [[9]]},
            {"attempt_1": [[9]], "attempt_2": [[2]]},
        ],
        "b": [{"attempt_1": [[9]], "attempt_2": [[3]]}],
    }
    canonical = json.dumps(submission, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    submission_path = phase / "submission.json"
    submission_path.write_bytes(canonical + b"\n")
    records = {
        "metadata": {
            "checkpoint_sequence": 7,
            "last_checkpoint_unix": 120.0,
            "last_checkpoint_record_count": 3,
            "last_checkpoint_submission_sha256": hashlib.sha256(canonical).hexdigest(),
        },
        "records": [
            {"task_id": "a", "test_index": 0},
            {"task_id": "a", "test_index": 1},
            {"task_id": "b", "test_index": 0},
        ],
    }
    (phase / "records.json").write_text(json.dumps(records, sort_keys=True) + "\n")

    clock = {"value": 100.0}

    def now():
        clock["value"] += 1.0
        return clock["value"]

    namespace = {
        "Path": Path,
        "json": json,
        "hashlib": hashlib,
        "os": os,
        "sys": __import__("sys"),
        "subprocess": subprocess,
        "WORK": work,
        "STARTED": 100.0,
        "PUBLIC_SCORE_CONTEXT": None,
        "COMPETITION_MODE": "visible_evaluation",
        "HIDDEN_RERUN": False,
        "LAST_OBSERVED_CHECKPOINT_ID": None,
        "now": now,
        "remaining": lambda: 1000.0,
        "STATE": {"public_scorer": {}},
        "PUBLIC_SCORE_WORKER_SOURCE": Path(__file__).resolve().parents[1].joinpath(
            "scripts", "score_opencode_public_live.py"
        ).read_text(encoding="utf-8"),
    }
    for function in _dynamic_functions(
        "_valid_grid", "_immutable_write_bytes", "_read_bound_records",
        "_evaluation_solutions_file", "_prepare_public_score_context",
        "_append_observation", "_observation_seen", "_write_score_curve",
        "_score_checkpoint_isolated", "_observe_submission",
    ):
        exec(compile(ast.Module(body=[function], type_ignores=[]), "observer", "exec"), namespace)

    namespace["PUBLIC_SCORE_CONTEXT"] = namespace["_prepare_public_score_context"](challenge_path, panel)
    event = namespace["_observe_submission"](submission, submission_path)

    assert event["score_status"] == "final"  # all queries have immutable records, even though b misses
    assert event["official_top1_points"] == pytest.approx(0.5)
    assert event["official_top2_points"] == pytest.approx(2.0)
    score_dir = work / "score_observations"
    assert (score_dir / event["score_file"]).is_file()
    curve = json.loads((score_dir / "score_curve.json").read_text())
    assert curve["points"][0]["official_top1_points"] == pytest.approx(0.5)
    assert curve["no_oracle_union"] is True
    assert "ARC_PUBLIC_SCORE_OBSERVATION" in capsys.readouterr().out


def test_hidden_context_gate_never_probes_solution_path(tmp_path):
    # Hidden runs must fail at the split gate before deriving a sibling
    # solution path, even if a tempting test/evaluation solution exists.
    challenge_path = tmp_path / "arc-agi_test_challenges.json"
    challenge_path.write_text(json.dumps(_panel()) + "\n")
    (tmp_path / "arc-agi_evaluation_solutions.json").write_text("should not be read")
    namespace = {
        "Path": Path,
        "json": json,
        "hashlib": hashlib,
        "os": os,
        "WORK": tmp_path / "run",
        "COMPETITION_MODE": "hidden_test",
        "HIDDEN_RERUN": True,
        "STATE": {},
        "_evaluation_solutions_file": lambda _path: (_ for _ in ()).throw(
            AssertionError("hidden path attempted to resolve solutions")
        ),
        "_immutable_write_bytes": lambda *_args: (_ for _ in ()).throw(
            AssertionError("hidden path attempted scorer setup")
        ),
    }
    function = next(
        item for item in _dynamic_functions("_prepare_public_score_context")
        if item.name == "_prepare_public_score_context"
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), "hidden_gate", "exec"), namespace)
    with pytest.raises(RuntimeError, match="disabled for hidden"):
        namespace["_prepare_public_score_context"](challenge_path, _panel())
