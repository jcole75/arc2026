from __future__ import annotations

import json
from pathlib import Path

from scripts.arcsmith_kgmon_gpu_canary_20260927 import (
    MISSING_ID,
    NOVEL_ID,
    audit_canary,
    prepare_canary,
)


def _getter_kgmon(samples):
    samples = list(samples)
    return len(samples) - sum(float(value) for sample in samples for value in sample["score_aug"]) / len(samples)


def _record(task_id: str, candidate, *, source: str = "final_code", status: str = "success") -> dict:
    return {
        "task_id": task_id,
        "task_group_id": task_id,
        "test_index": 0,
        "code_candidate_final": candidate,
        "code_candidate_source": source,
        "source_written": True,
        "training_ok_final": True,
        "status": status,
        "audit": {
            "protocol_clean": True,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_prepare_canary_uses_exact_lowest_two_and_defers_missing(tmp_path):
    info = prepare_canary(tmp_path, _getter_kgmon)

    assert info["selected_query_ids"] == ["f0000000_0", "f0000001_0"]
    assert info["job_ids"] == ["f0000000", "f0000001", "f0000008"]
    assert all(
        len(job_id) == 8 and all(char in "0123456789abcdef" for char in job_id)
        for job_id in info["job_ids"]
    )
    assert not set(info["job_ids"]) & {"0934a4d8", "36a08778", "981571dc", "aa4ec2a5"}
    assert info["admission"]["existing_hole_order_after_selected"] == ["f0000008_0"]
    assert all("output" not in pair for task in info["challenges"].values() for pair in task["test"])
    assert all("solver" not in task and "solver_source" not in task for task in info["challenges"].values())
    assert len(info["challenges"][NOVEL_ID]["train"]) == 3
    assert info["challenges"][NOVEL_ID]["test"][0]["input"] != [[1]]


def test_audit_accepts_live_merge_and_cpu_replays(tmp_path):
    info = prepare_canary(tmp_path, _getter_kgmon)
    records = [
        _record(NOVEL_ID, [[3]]),
        _record("f0000001", [[3]]),
        _record(MISSING_ID, [[3]]),
    ]
    from src.modules.nvarc_opencode_ensemble import merge_nvarc_with_opencode

    final, _stats = merge_nvarc_with_opencode(
        info["baseline"], records, info["challenges"], info["slots"]
    )
    _write_json(
        tmp_path / "records.json",
        {
            "records": records,
            "metadata": {
                "concurrency": 16,
                "job_order": "kgmon",
                "job_dispatch_phases": [
                    {
                        "phase": "selected_kgmon",
                        "planned_task_ids": ["f0000000", "f0000001"],
                        "completed_task_ids": ["f0000000", "f0000001"],
                        "started_unix": 1,
                        "finished_unix": 2,
                        "exhausted": True,
                    },
                    {
                        "phase": "missing_answers",
                        "planned_task_ids": [MISSING_ID],
                        "completed_task_ids": [MISSING_ID],
                        "started_unix": 3,
                        "finished_unix": 4,
                        "exhausted": True,
                    },
                ],
            },
        },
    )
    _write_json(tmp_path / "submission.json", final)

    report = audit_canary(tmp_path)

    assert report["passed"] is True
    assert report["checks"]["audit_completed"] is True
    assert report["checks"]["selected_query_ids_exact"] is True
    assert report["checks"]["final_matches_verified_merge"] is True
    assert report["checks"]["duplicate_preserved"] is True
    assert report["replay"] == {
        "old_attempt_1": True,
        "old_attempt_2": True,
        "absent": True,
        "error": True,
    }


def test_audit_failure_is_saved_and_never_reports_pass(tmp_path):
    info = prepare_canary(tmp_path, _getter_kgmon)
    _write_json(tmp_path / "records.json", {"records": [], "metadata": {}})
    _write_json(tmp_path / "submission.json", info["baseline"])

    report = audit_canary(tmp_path)

    assert report["passed"] is False
    assert report["checks"]["audit_completed"] is False
    saved = json.loads((tmp_path / "CANARY_AUDIT.json").read_text(encoding="utf-8"))
    assert saved["passed"] is False
