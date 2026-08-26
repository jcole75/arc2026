from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
from scripts.orchestrate_opencode_experiment_queue import (
    build_jobs,
    load_plan,
    run_queue,
)


def _write_plan(path: Path, fake_runner: Path, *, concurrency: int = 2) -> None:
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "target_concurrency": concurrency,
                "experiments": [
                    {
                        "name": "arm_a",
                        "task_ids": ["a1", "a2", "a3"],
                        "argv": [sys.executable, str(fake_runner)],
                    },
                    {
                        "name": "arm_b",
                        "task_ids": ["b1", "b2"],
                        "argv": [sys.executable, str(fake_runner)],
                    },
                ],
            }
        )
    )


def _write_fake_runner(path: Path) -> None:
    path.write_text(
        """
import argparse, json, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--allowed-task-ids')
p.add_argument('--concurrency')
p.add_argument('--output')
p.add_argument('--records-output')
p.add_argument('--scratch-root')
a=p.parse_args()
time.sleep(0.04)
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
Path(a.output).write_text('{}')
Path(a.records_output).write_text(json.dumps({
    'metadata': {'finished_unix': time.time(), 'model_id': 'fake'},
    'records': [{'task_id': a.allowed_task_ids, 'test_index': 0}],
}))
""".strip()
        + "\n"
    )


def test_plan_rejects_managed_flags(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "target_concurrency": 2,
                "experiments": [
                    {
                        "name": "bad",
                        "task_ids": ["x"],
                        "argv": ["python", "runner.py", "--concurrency", "9"],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="managed flags"):
        load_plan(plan_path)

    payload = json.loads(plan_path.read_text())
    payload["experiments"][0]["argv"] = [
        "python",
        "runner.py",
        "--concurrency=9",
    ]
    plan_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="managed flags"):
        load_plan(plan_path)


def test_jobs_are_arm_major_and_task_atomic(tmp_path: Path) -> None:
    fake = tmp_path / "fake.py"
    _write_fake_runner(fake)
    plan_path = tmp_path / "plan.json"
    _write_plan(plan_path, fake)
    jobs = build_jobs(load_plan(plan_path), tmp_path / "out")
    assert [job["key"] for job in jobs] == [
        "arm_a/a1",
        "arm_a/a2",
        "arm_a/a3",
        "arm_b/b1",
        "arm_b/b2",
    ]
    assert all(job["command"][-10:-8] == ["--allowed-task-ids", job["task_id"]] for job in jobs)
    assert all(job["command"][-8:-6] == ["--concurrency", "1"] for job in jobs)


def test_queue_backfills_and_resumes_without_relaunch(tmp_path: Path) -> None:
    fake = tmp_path / "fake.py"
    _write_fake_runner(fake)
    plan_path = tmp_path / "plan.json"
    _write_plan(plan_path, fake, concurrency=2)
    plan = load_plan(plan_path)
    output = tmp_path / "out"
    state_path = output / "state.json"

    assert (
        run_queue(
            plan=plan,
            output_root=output,
            state_path=state_path,
            poll_seconds=0.02,
        )
        == 0
    )
    state = json.loads(state_path.read_text())
    assert state["peak_active"] == 2
    assert state["completed_count"] == 5
    assert state["failed_count"] == 0
    starts = [event["key"] for event in state["launch_events"] if event["event"] == "start"]
    assert starts[:2] == ["arm_a/a1", "arm_a/a2"]
    assert starts.index("arm_a/a3") < starts.index("arm_b/b2")
    assert all(row["attempts"] == 1 for row in state["jobs"].values())
    arm_a = json.loads((output / "arm_a" / "aggregate.records.json").read_text())
    assert [row["task_id"] for row in arm_a["records"]] == ["a1", "a2", "a3"]
    assert arm_a["metadata"]["orchestrator"]["target_concurrency"] == 2
    assert arm_a["metadata"]["planned_task_count"] == 3
    assert arm_a["metadata"]["planned_query_count"] == 3
    assert "finished_unix" in arm_a["metadata"]

    assert (
        run_queue(
            plan=plan,
            output_root=output,
            state_path=state_path,
            poll_seconds=0.02,
        )
        == 0
    )
    resumed = json.loads(state_path.read_text())
    assert all(row["attempts"] == 1 for row in resumed["jobs"].values())


def test_state_rejects_changed_plan(tmp_path: Path) -> None:
    fake = tmp_path / "fake.py"
    _write_fake_runner(fake)
    plan_path = tmp_path / "plan.json"
    _write_plan(plan_path, fake)
    plan = load_plan(plan_path)
    output = tmp_path / "out"
    state_path = output / "state.json"
    assert (
        run_queue(
            plan=plan,
            output_root=output,
            state_path=state_path,
            poll_seconds=0.02,
        )
        == 0
    )
    changed = dict(plan)
    changed["target_concurrency"] = 3
    with pytest.raises(ValueError, match="plan hash mismatch"):
        run_queue(
            plan=changed,
            output_root=output,
            state_path=state_path,
            poll_seconds=0.02,
        )
    with pytest.raises(ValueError, match="job command hash mismatch"):
        run_queue(
            plan=plan,
            output_root=tmp_path / "different-output-root",
            state_path=state_path,
            poll_seconds=0.02,
        )
