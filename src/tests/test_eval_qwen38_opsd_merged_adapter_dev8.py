from __future__ import annotations

import pytest
from scripts.audit_qwen38_opsd_merged_dev8 import audit
from scripts.eval_qwen38_opsd_merged_adapter_dev8 import validate_frozen_inputs


def _protocol() -> dict[str, object]:
    return {
        "query_labels_used_for_training": False,
        "train_task_ids": [f"train-{index}" for index in range(16)],
        "dev_task_ids": [f"dev-{index}" for index in range(8)],
    }


def _reference() -> dict[str, object]:
    rows = [
        {"task_id": f"dev-{index}", "test_index": 0, "view": 0}
        for index in range(8)
    ]
    rows.extend(
        {"task_id": f"dev-{index}", "test_index": 1, "view": 0}
        for index in range(3)
    )
    return {"rows_detail": rows}


def test_validate_frozen_inputs_accepts_exact_dev8_query_order() -> None:
    dev_ids, query_keys = validate_frozen_inputs(_protocol(), _reference())

    assert dev_ids == [f"dev-{index}" for index in range(8)]
    assert len(query_keys) == 11


def test_validate_frozen_inputs_rejects_train_dev_overlap() -> None:
    protocol = _protocol()
    protocol["train_task_ids"] = ["dev-0"]

    with pytest.raises(ValueError, match="overlap"):
        validate_frozen_inputs(protocol, _reference())


def test_validate_frozen_inputs_rejects_nonidentity_reference() -> None:
    reference = _reference()
    reference["rows_detail"][0]["view"] = 1  # type: ignore[index]

    with pytest.raises(ValueError, match="identity-view"):
        validate_frozen_inputs(_protocol(), reference)


def test_audit_recomputes_quality_and_speedup() -> None:
    reference = _reference()
    for index, row in enumerate(reference["rows_detail"]):  # type: ignore[union-attr]
        row.update(  # type: ignore[union-attr]
            {
                "prediction": [[index % 10]],
                "target": [[index % 10]],
                "exact": True,
            }
        )
    reference.update({"exact_tasks": 8, "exact_rows": 11, "elapsed_seconds": 20.0})
    merged = {
        "rows": 11,
        "tasks": 8,
        "exact_rows": 11,
        "exact_tasks": 8,
        "elapsed_seconds": 10.0,
        "rows_detail": reference["rows_detail"],
    }
    run = {
        "status": "complete",
        "adapter_merged": True,
        "query_labels_used_for_training": False,
        "development_labels_in_model_prompt": False,
        "dev_task_ids": _protocol()["dev_task_ids"],
        "merged_evaluation": merged,
    }

    result = audit(run, _protocol(), reference)

    assert result["status"] == "passed"
    assert result["quality_delta_exact_tasks"] == 0
    assert result["evaluation_speedup_vs_reference"] == 2.0


def test_audit_rejects_stored_exact_flag_mismatch() -> None:
    reference = _reference()
    rows = reference["rows_detail"]  # type: ignore[assignment]
    for row in rows:  # type: ignore[union-attr]
        row.update({"prediction": [[1]], "target": [[1]], "exact": True})
    reference.update({"exact_tasks": 8, "exact_rows": 11, "elapsed_seconds": 20.0})
    bad_rows = [dict(row) for row in rows]  # type: ignore[union-attr]
    bad_rows[0]["exact"] = False
    run = {
        "status": "complete",
        "adapter_merged": True,
        "query_labels_used_for_training": False,
        "development_labels_in_model_prompt": False,
        "dev_task_ids": _protocol()["dev_task_ids"],
        "merged_evaluation": {
            "rows": 11,
            "tasks": 8,
            "exact_rows": 11,
            "exact_tasks": 8,
            "elapsed_seconds": 10.0,
            "rows_detail": bad_rows,
        },
    }

    with pytest.raises(ValueError, match="exact flag"):
        audit(run, _protocol(), reference)
