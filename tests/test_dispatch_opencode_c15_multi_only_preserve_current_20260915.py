from copy import deepcopy

import pytest

from scripts.dispatch_opencode_c15_multi_only_preserve_current_20260915 import (
    RUN_ID,
    validate_preparation,
)


def minimal_receipt():
    return {
        "schema": "opencode-c15-multi-only-preserve-current-preparation-v1",
        "status": "prepared_locally_not_uploaded_not_queued_not_scored",
        "treatment_run_id": RUN_ID,
        "source_run_id": "opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260918_20260915_v1",
        "task_count": 30,
        "query_count": 63,
        "visible_test_count_distribution": {"2": 27, "3": 3},
        "retained_source_multi_test_task_ids": [f"r{i}" for i in range(12)],
        "all_public_eval_three_test_task_ids": ["a", "b", "c"],
        "query_outputs_read": False,
        "scores_read": False,
        "outcomes_read": False,
        "query_labels_deployed": False,
        "treatment_bundle": "/missing",
        "treatment_manifest_sha256": "x",
    }


@pytest.mark.parametrize("field,value", [
    ("query_count", 62),
    ("visible_test_count_distribution", {"2": 28, "3": 2}),
    ("query_outputs_read", True),
    ("scores_read", True),
    ("outcomes_read", True),
    ("query_labels_deployed", True),
])
def test_validate_preparation_rejects_contract_changes_before_filesystem(field, value):
    receipt = deepcopy(minimal_receipt())
    receipt[field] = value
    with pytest.raises(RuntimeError, match="preparation contract changed"):
        validate_preparation(receipt)
