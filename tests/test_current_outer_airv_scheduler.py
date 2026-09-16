import importlib.util
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    path = ROOT / "scripts/run_nvarc_opencode_fallback.py"
    spec = importlib.util.spec_from_file_location("current_outer_airv_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _row(task_id, grid, *, verified=True):
    return {
        "task_id": task_id,
        "test_index": 0,
        "attempt_1": grid if verified else None,
        "attempt_2": None,
        "attempt_1_source": "final_code" if verified else None,
        "training_ok_final": verified,
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }


def test_outer_airv_verification_requires_final_code_and_training_pass():
    runner = _load_runner()
    query_specs = [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}]
    assert runner._outer_airv_view_is_verified("task", query_specs, [_row("task", [[1]])])
    assert not runner._outer_airv_view_is_verified(
        "task", query_specs, [{**_row("task", [[1]]), "attempt_1_source": "airv_vote"}]
    )
    assert not runner._outer_airv_view_is_verified(
        "task", query_specs, [_row("task", [[1]], verified=False)]
    )


def test_outer_airv_max2_redirects_unverified_and_selects_two_label_free_candidates(
    tmp_path, monkeypatch
):
    runner = _load_runner()
    completed = []

    def evaluate(item, challenges, args, endpoint):
        task_id = str(item["task_id"])
        sample_index = int(item["sample_index"])
        completed.append((task_id, sample_index))
        verified = task_id == "a" or sample_index == 1
        grid = [[sample_index + 1]] if verified else None
        return [_row(task_id, grid, verified=verified)]

    monkeypatch.setattr(runner, "_evaluate_progressive_view", evaluate)
    monkeypatch.setattr(
        runner, "publish_progress", lambda **kwargs: {"remaining_empty_slots": 2}
    )
    task = {
        "train": [{"input": [[0]], "output": [[1]]}],
        "test": [{"input": [[0]]}],
    }
    jobs = [
        {
            "task_id": task_id,
            "priority": 0,
            "queries": [{"test_index": 0, "empty_slots": ["attempt_1", "attempt_2"]}],
        }
        for task_id in ("a", "b")
    ]
    args = SimpleNamespace(
        scratch_root=tmp_path,
        progressive_repair_opencode_variant=None,
        opencode_variant="xhigh",
        allow_unclean_protocol=False,
        outer_airv_max_samples_per_task=2,
    )
    records, _ = runner._run_outer_airv(
        args=args,
        challenges={"a": task, "b": task},
        jobs=jobs,
        endpoints=["http://one", "http://two"],
        records=[],
        nvarc_submission={},
        slot_report={},
        output_path=tmp_path / "submission.json",
        records_path=tmp_path / "records.json",
        metadata={"resume_manifest": {"settings": {}}},
        stop_at=float("inf"),
    )
    assert sorted(completed) == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    assert len(records) == 2
    by_task = {row["task_id"]: row for row in records}
    assert by_task["a"]["attempt_1"] is not None
    assert by_task["a"]["attempt_2"] is not None
    assert by_task["a"]["airv_views"] == ["identity-0000", "rot90-0001"]
    assert by_task["b"]["attempt_1"] is not None
    assert by_task["b"]["attempt_2"] is None
