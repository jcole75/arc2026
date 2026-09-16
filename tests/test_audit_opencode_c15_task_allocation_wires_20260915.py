import pytest

import scripts.audit_opencode_c15_task_allocation_wires_20260915 as audit
from scripts.audit_opencode_c15_task_allocation_wires_20260915 import indexed


def root(request_id, *, body="body"):
    return {
        "request_id": request_id,
        "user_prompt_sha256": "prompt",
        "normalized_body_sha256": body,
        "seed": 17,
        "model": "model",
        "max_tokens": 100,
        "roles": ["system", "user"],
        "tool_names": ["bash"],
    }


def test_indexed_deduplicates_exact_capture_repeats():
    result = indexed([root("a"), root("b")], "run")
    assert list(result) == ["prompt"]
    assert result["prompt"]["request_ids"] == ["a", "b"]


def test_indexed_rejects_conflicting_same_prompt_payload():
    with pytest.raises(RuntimeError, match="conflicting duplicate"):
        indexed([root("a"), root("b", body="changed")], "run")


def test_compare_requires_all_30_shared_task_payloads(monkeypatch):
    control = []
    treatment = []
    for index in range(30):
        left = root(f"c{index}", body=f"body-{index}")
        right = root(f"t{index}", body=f"body-{index}")
        left["user_prompt_sha256"] = right["user_prompt_sha256"] = f"prompt-{index}"
        left["seed"] = right["seed"] = 20260917
        control.append(left)
        treatment.append(right)
    monkeypatch.setattr(audit, "fetch", lambda run_id: control if run_id == "c" else treatment)
    result = audit.compare(20260917, "c", "t")
    assert result["status"] == "shared_task_payloads_match"
    assert result["shared_task_payloads"] == 30
    treatment.pop()
    result = audit.compare(20260917, "c", "t")
    assert result["status"] == "paired_wire_mismatch"
