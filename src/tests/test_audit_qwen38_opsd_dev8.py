from copy import deepcopy

import pytest

from audit_qwen38_opsd_dev8 import audit


def _fixture():
    dev = [f"d{i}" for i in range(8)]
    train = [f"t{i}" for i in range(12)]
    rows = []
    for index, task_id in enumerate(dev):
        target = [[index]]
        rows.append(
            {
                "task_id": task_id,
                "test_index": 0,
                "view": 0,
                "prediction": target,
                "target": target,
                "exact": True,
                "hit_token_cap": False,
            }
        )
    evaluation = {
        "tasks": 8,
        "rows": 8,
        "exact_rows": 8,
        "parse_rows": 8,
        "exact_tasks": 8,
        "capped_rows": 0,
        "rows_detail": rows,
    }
    run = {
        "status": "complete",
        "objective": "opsd",
        "query_labels_used_for_training": False,
        "train_task_ids": train,
        "dev_task_ids": dev,
        "trace": [{"update": i, "task_id": train[i]} for i in range(1, 11)],
        "evaluations": {step: deepcopy(evaluation) for step in ("0", "1", "3", "10")},
    }
    protocol = {
        "query_labels_used_for_training": False,
        "train_task_ids": train,
        "dev_task_ids": dev,
    }
    return run, protocol


def test_audit_recomputes_all_checkpoints():
    run, protocol = _fixture()
    result = audit(run, protocol)
    assert result["status"] == "passed"
    assert result["best_step"] == "0"
    assert result["evaluations"]["10"]["exact_tasks"] == 8


def test_audit_rejects_tampered_exact_flag():
    run, protocol = _fixture()
    run["evaluations"]["3"]["rows_detail"][0]["exact"] = False
    with pytest.raises(ValueError, match="exact flag disagrees"):
        audit(run, protocol)


def test_audit_rejects_dev_task_in_training_trace():
    run, protocol = _fixture()
    run["trace"][0]["task_id"] = run["dev_task_ids"][0]
    with pytest.raises(ValueError, match="outside the frozen training split"):
        audit(run, protocol)


def test_audit_accepts_preregistered_extended_checkpoints():
    run, protocol = _fixture()
    evaluation = deepcopy(run["evaluations"]["0"])
    protocol["checkpoints"] = [5, 15, 50]
    run["trace"] = [
        {"update": i, "task_id": run["train_task_ids"][(i - 1) % len(run["train_task_ids"])]}
        for i in range(1, 51)
    ]
    run["evaluations"] = {
        step: deepcopy(evaluation) for step in ("0", "5", "15", "50")
    }

    result = audit(run, protocol)

    assert result["trace_updates"] == 50
    assert set(result["evaluations"]) == {"0", "5", "15", "50"}
