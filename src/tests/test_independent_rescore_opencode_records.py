from scripts.independent_rescore_opencode_records import rescore


def _record(task, index, attempt_1, attempt_2=None, *, inspection=False, error=None):
    return {
        "task_id": task,
        "test_index": index,
        "attempt_1": attempt_1,
        "attempt_2": attempt_2,
        "seconds": 10.0,
        "error": error,
        "audit": {
            "protocol_clean": True,
            "solver_output_inspection_attempts": ["ran solver"] if inspection else [],
            "successful_forbidden_execution": [],
        },
    }


def test_fractional_task_macro_and_strict_task_exclusion():
    target = [[1]]
    records = {
        "metadata": {"elapsed_seconds": 20.0},
        "records": [
            _record("a", 0, target),
            _record("a", 1, [[0]], target),
            _record("b", 0, target, inspection=True),
        ],
    }
    solutions = {"a": [target, target], "b": [target]}
    state = {
        "elapsed_seconds": 12.0,
        "jobs": {
            "x/a": {"task_id": "a", "elapsed_seconds": 5.0},
            "x/b": {"task_id": "b", "elapsed_seconds": 7.0},
        },
    }

    report = rescore(records, solutions, state)

    assert report["query_top1"] == 2
    assert report["query_top2"] == 3
    assert report["official_top1_points"] == 1.5
    assert report["official_top2_points"] == 2.0
    assert report["strict_inspection_tasks"] == ["b"]
    assert report["strict_top1_points"] == 0.5
    assert report["strict_top2_points"] == 1.0
    assert report["task_time_sum_seconds"] == 12.0
    assert report["orchestrator_wall_seconds"] == 12.0


def test_manifest_mismatch_is_rejected():
    records = {"records": [_record("a", 0, [[1]])]}
    solutions = {"a": [[[1]], [[1]]]}

    try:
        rescore(records, solutions)
    except ValueError as exc:
        assert "query manifest mismatch" in str(exc)
    else:
        raise AssertionError("missing query record was accepted")


def test_stopped_orchestrator_uses_updated_wall_clock():
    target = [[1]]
    records = {"records": [_record("a", 0, target)]}
    state = {
        "started_unix": 100.0,
        "updated_unix": 112.5,
        "jobs": {"x/a": {"task_id": "a", "elapsed_seconds": 5.0}},
    }

    report = rescore(records, {"a": [target]}, state)

    assert report["orchestrator_wall_seconds"] == 12.5


def test_terminal_error_without_duration_is_reported_as_unknown():
    target = [[1]]
    row = _record("a", 0, None, error="worker failed before timing was attached")
    row["seconds"] = None

    report = rescore({"records": [row]}, {"a": [target]})

    assert report["official_top1_points"] == 0.0
    assert report["error_queries"] == 1
    assert report["task_time_complete"] is False
    assert report["task_time_known_tasks"] == 0
    assert report["task_time_missing_tasks"] == ["a"]
    assert report["task_time_sum_seconds"] == 0
    assert report["task_time_median_seconds"] is None
