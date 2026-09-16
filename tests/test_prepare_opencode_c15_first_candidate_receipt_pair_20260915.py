import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "docs/experiments/opencode_c15_first_candidate_receipt_pair_preparation_20260915.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_receipt_pair_is_label_safe_and_one_factor():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["status"] == "prepared_locally_not_uploaded_not_queued_not_scored"
    assert receipt["query_labels_deployed"] is False
    assert receipt["promotion_authorized"] is False
    assert receipt["task_count"] == 30
    assert receipt["query_count"] == 49
    assert receipt["concurrency"] == 15
    assert receipt["external_budget_seconds_each"] == 3600.0
    assert [row["name"] for row in receipt["arms"]] == ["control", "treatment"]
    assert [row["first_candidate_verifier_receipt"] for row in receipt["arms"]] == [False, True]
    assert receipt["pair_validation"]["only_behavioral_setting"] == "first_candidate_verifier_receipt"
    assert receipt["pair_validation"]["file_differences"] == ["PLAN.json", "SHA256SUMS"]

    plans = []
    for row in receipt["arms"]:
        bundle = Path(row["bundle"])
        assert _sha(bundle / "SHA256SUMS") == row["manifest_sha256"]
        assert _sha(bundle / "PLAN.json") == row["plan_sha256"]
        assert not list(bundle.rglob("*.pyc"))
        assert not list(bundle.rglob("__pycache__"))
        plan = json.loads((bundle / "PLAN.json").read_text())
        assert plan["query_labels_deployed"] is False
        assert plan["promotion_authorized"] is False
        assert plan["first_candidate_verifier_receipt"] is row["first_candidate_verifier_receipt"]
        plans.append(plan)

    changed = {
        key for key in set(plans[0]) | set(plans[1])
        if plans[0].get(key) != plans[1].get(key)
    }
    assert changed == {
        "container", "experiment", "first_candidate_verifier_receipt", "predecessor",
        "receipt_pair_arm", "receipt_pair_position", "remote_bundle", "remote_output", "run_id",
    }
    for path, digest in receipt["pair_validation"]["identical_instrumentation_sha256"].items():
        assert _sha(Path(receipt["arms"][0]["bundle"]) / path) == digest
        assert _sha(Path(receipt["arms"][1]["bundle"]) / path) == digest
