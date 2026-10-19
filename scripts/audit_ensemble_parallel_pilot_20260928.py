"""Audit the frozen two-worker ARC1.5 pilot without reading test labels."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "work/ensemble_selection_20260928/bundle_parallel_pilot_r4"
RECEIPTS = ROOT / "work/ensemble_selection_20260928/parallel_pilot_r4_receipts"
OUT = ROOT / "work/ensemble_selection_20260928/parallel_pilot_r4_audit.json"


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    plan = read(BUNDLE / "PLAN.json")["parallel_pilot"]
    state = read(RECEIPTS / "STATE.json")
    assert state["status"] == "PROCESSES_COMPLETE"
    tasks_seen = set()
    shard_receipts = {}
    for shard, task_ids in plan["shards"].items():
        p = RECEIPTS / f"shard_{shard}"
        challenge = read(BUNDLE / "data" / f"arc15_pilot_{shard}_challenges.json")
        assert set(challenge) == set(task_ids)
        assert not tasks_seen.intersection(task_ids)
        tasks_seen.update(task_ids)
        assert all("output" not in item for task in challenge.values() for item in task["test"])
        summary, submission = read(p / "summary.json"), read(p / "submission.json")
        assert summary["prediction_only"] and summary["score"] is None
        assert not summary["label_safety"]["solutions_file_opened"]
        assert summary["worker_queue_drained"] and not summary["runtime_errors"]
        assert summary["run_valid"] and not summary["fallback_result_keys"]
        assert set(submission) == set(task_ids)
        assert (summary["executed_settings"]["train_aug_count"],
                summary["executed_settings"]["inference_aug_count"],
                summary["executed_settings"]["rescore_aug_count"]) == (32, 16, 8)
        expected = sum(len(task["test"]) for task in challenge.values()) * 16
        training = [read(path) for path in (p / "training_health").glob("*.json")]
        inference = [read(path) for path in (p / "inference_health").glob("*.json")]
        assert len(training) == len(task_ids)
        assert all(t["passed"] and t["finite_loss"] and math.isfinite(t["training_loss"]) for t in training)
        assert sum(r["planned_count"] for r in inference) == expected
        assert sum(r["completed_count"] for r in inference) == expected
        assert all(not r["error"] and not r["partial"] for r in inference)
        assert set(summary["expected_result_keys"]) == set(summary["result_keys"])
        proc = state["shards"][shard]
        assert proc["returncode"] == 0 and not proc["hard_timeout"]
        assert proc["elapsed_seconds"] < plan["hard_cap_seconds"]
        shard_receipts[shard] = {
            "task_ids": task_ids,
            "finite_training_receipts": len(training),
            "completed_inference_views": expected,
            "elapsed_seconds": proc["elapsed_seconds"],
            "candidate_queries": len(summary["decoded_result_keys"]),
            "worker_pid": proc["worker_pid"],
        }
    assert tasks_seen == {"task_1", "task_2", "task_3", "task_4"}
    first = min(datetime.fromisoformat(x["started_utc"]) for x in state["shards"].values())
    last = max(datetime.fromisoformat(x["finished_utc"]) for x in state["shards"].values())
    wall = (last - first).total_seconds()
    report = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ACCEPTED_CHALLENGE_ONLY_THROUGHPUT_PILOT",
        "shards": shard_receipts,
        "total_tasks": len(tasks_seen),
        "total_inference_views": sum(x["completed_inference_views"] for x in shard_receipts.values()),
        "concurrent_wall_seconds": wall,
        "sum_worker_elapsed_seconds": sum(x["elapsed_seconds"] for x in shard_receipts.values()),
        "timing_qualification": "Overlapped worker time is not a matched serial counterfactual or L4 throughput measurement.",
        "accuracy": "unscored; no solution labels opened",
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
