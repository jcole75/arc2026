import importlib.util
import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location("c10b", Path(__file__).parents[1] / "scripts/task_c10b_vast_20261012.py")
c10b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c10b)


@pytest.fixture
def provider(monkeypatch, tmp_path):
    live, creates = [], []
    offer = dict(id=c10b.c10.OFFER_ID, gpu_name="L4", num_gpus=4, rentable=True, rented=False,
                 disk_space=1334, cpu_ram=257406, dph_base=1.0666666667, storage_cost=0.2)
    def api(token, endpoint, method="GET", body=None):
        if endpoint == "/v0/users/current/":
            return {"credit": 9.1559430493}
        if endpoint == "/v0/bundles/":
            return {"offers": [offer]}
        if endpoint.startswith("/v0/asks/"):
            creates.append(body)
            row = {"id": 100 + len(creates), "label": body["label"]}
            live.append(row)
            return {"success": True, "new_contract": row["id"]}
        if method == "DELETE":
            instance_id = int(endpoint.strip("/").split("/")[-1])
            live[:] = [r for r in live if r["id"] != instance_id]
            return {"success": True}
        raise AssertionError((endpoint, method))
    monkeypatch.setattr(c10b.c10, "api", api)
    monkeypatch.setattr(c10b.c10, "list_instances", lambda token: list(live))
    c10b.c10.save(tmp_path / "heartbeat.json", {"unix": time.time()})
    return tmp_path, live, creates


def test_create_contains_permission_repair_and_second_image():
    payload = c10b.creation_payload(1)
    assert payload["onstart"].index("chown root:root") < payload["onstart"].index("chmod 600")
    assert "chmod 700 /root/.ssh" in payload["onstart"]
    assert "vastai/base-image" in c10b.creation_payload(2)["image"]


def test_second_requires_destroy_and_third_is_never_sent(provider):
    root, live, creates = provider
    first = c10b.rent("local", root)
    with pytest.raises(RuntimeError, match="prior attempt"):
        c10b.rent("local", root)
    c10b.destroy_attempt("local", root / "attempt1", "test")
    second = c10b.rent("local", root)
    assert second["destroy_by_unix"] <= first["destroy_by_unix"]
    c10b.destroy_attempt("local", root / "attempt2", "test")
    with pytest.raises(RuntimeError, match="exhausted"):
        c10b.rent("local", root)
    assert len(creates) == 2
    assert live == []


def test_ambiguous_put_consumes_attempt_and_prevents_second(provider, monkeypatch):
    root, live, creates = provider
    original = c10b.c10.api
    def lost_response(token, endpoint, method="GET", body=None):
        result = original(token, endpoint, method, body)
        if endpoint.startswith("/v0/asks/"):
            raise TimeoutError("response lost after provider creation")
        return result
    monkeypatch.setattr(c10b.c10, "api", lost_response)
    with pytest.raises(TimeoutError):
        c10b.rent("local", root)
    assert len(c10b.attempts(root)) == 1
    c10b.destroy_attempt("local", root / "attempt1", "ambiguous")
    with pytest.raises(RuntimeError, match="ambiguous"):
        c10b.rent("local", root)
    assert len(creates) == 1
    assert not live


def test_unrelated_instance_prevents_rental_and_is_not_destroyed(provider):
    root, live, creates = provider
    live.append({"id": 999, "label": "someone-else"})
    with pytest.raises(RuntimeError, match="already exists"):
        c10b.rent("local", root)
    assert creates == []
    assert live[0]["id"] == 999


@pytest.mark.parametrize("verified,now,expected", [(False, 1600, "ssh_not_verified_within_10_minutes"),
                                                   (True, 1600, None), (True, 2000, "hard_deadline")])
def test_ssh_gate_cannot_extend_spending(verified, now, expected):
    receipt = {"ssh_by_unix": 1600, "destroy_by_unix": 2000}
    assert c10b.gate_reason(receipt, 9.15, now, verified) == expected


def test_credit_increase_does_not_raise_initial_authorization(provider):
    root, live, creates = provider
    c10b.rent("local", root)
    session = json.loads((root / "session.json").read_text())
    assert session["authorized_initial_credit"] <= c10b.CREDIT_CAP
    assert c10b.initial_remaining(root) <= session["authorized_initial_credit"]
