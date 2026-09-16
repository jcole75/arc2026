from scripts.audit_opencode_rescue_replication_wires_20260915 import compare


def row(prompt: str, seed: int, body: str) -> dict:
    return {
        "request_id": prompt,
        "user_prompt_sha256": prompt,
        "normalized_body_sha256": body,
        "seed": seed,
    }


def test_compare_accepts_only_seed_change(monkeypatch):
    monkeypatch.setattr(
        "scripts.audit_opencode_rescue_replication_wires_20260915.REFERENCE",
        {"off": "ref"},
    )
    reference = [row(str(i), 20260910, f"body-{i}") for i in range(15)]
    current = [row(str(i), 20260915, f"body-{i}") for i in reversed(range(15))]
    result = compare("off", 20260915, "current", reference, current)
    assert result["status"] == "first_wave_live_wire_match"
    assert result["all_current_normalized_bodies_equal_reference"] is True


def test_compare_rejects_body_change(monkeypatch):
    monkeypatch.setattr(
        "scripts.audit_opencode_rescue_replication_wires_20260915.REFERENCE",
        {"off": "ref"},
    )
    reference = [row(str(i), 20260910, f"body-{i}") for i in range(15)]
    current = [row(str(i), 20260915, f"body-{i}") for i in range(15)]
    current[7]["normalized_body_sha256"] = "different"
    result = compare("off", 20260915, "current", reference, current)
    assert result["status"] == "live_wire_mismatch"
