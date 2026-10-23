"""The whole path with Jack's own client: upload, submit, the dispatcher's checks, a box (the real agent) running,
a preemption with outputs put back, and the download checked byte for byte."""
import datetime as dt
import json
from pathlib import Path

import box_agent
import dispatch
import jobs as J

T0 = dt.datetime(2026, 10, 20, 15, 0, tzinfo=dt.timezone.utc)
VM_CODE = ("#!/bin/bash\n", "# agent\n")


def at(m):
    return T0 + dt.timedelta(minutes=m)


def check(store, gce, m):
    t = dispatch.Tick(store, gce, now=at(m), vm_code=VM_CODE)
    t.run()
    return t.report


def make_dir(tmp_path):
    d = tmp_path / "exp1"
    (d / "data").mkdir(parents=True)
    (d / "run.sh").write_text("echo hi\n")
    (d / "data" / "big.bin").write_bytes(bytes(range(256)) * (J.PART // 256 + 1000))   # two parts
    return d


def box_runs(store, gcs, tmp_path, jid, n, user="jack", outputs=None, done=True, monkeypatch=None):
    """What the startup script does, with the agent's real commands."""
    root = J.attempt_root(user, jid, n)
    k = tmp_path / f"box{n}"
    k.mkdir()
    gcs.download(f"{root}/spec.json", k / "spec.json")
    box_agent.cmd_inputs(gcs, k / "spec.json", k / "input")
    box_agent.cmd_restore(gcs, k / "spec.json", k / "working")
    for rel, data in (outputs or {}).items():
        (k / "working" / rel).parent.mkdir(parents=True, exist_ok=True)
        (k / "working" / rel).write_bytes(data)
    monkeypatch.setattr(box_agent, "STATE", k / "sync-state.json")
    box_agent.cmd_sync(gcs, k / "working", root)
    if done:
        box_agent.cmd_done(gcs, root, "exited", "true", "0", f"arc2-{jid[:10]}-a{n}")
    return k


def test_upload_submit_preempt_resume_download(store, gce, gcs, client_for, tmp_path, monkeypatch):
    c = client_for("jack")
    d = make_dir(tmp_path)
    jid = c.submit_box("exp1", d, "run.sh", hours=2, network=True, env={"SEED": "1"})
    assert c.submit_box("exp1", d, "run.sh") == jid                      # same label: same job, no second upload
    v = c.job("exp1")
    assert v["state"]["status"] == "queued" and v["job"]["entry"] == "run.sh"

    rep = check(store, gce, 0)
    assert rep["launched"] and rep["launched"][0]["zone"] == "us-east4-a"
    zone, body = gce.inserts[0]
    assert body["scheduling"]["provisioningModel"] == "SPOT"
    assert body["serviceAccounts"][0]["email"] == "arc2-box-jack@x.iam.gserviceaccount.com"
    assert body["serviceAccounts"][0]["scopes"] == ["https://www.googleapis.com/auth/devstorage.read_write"]
    md = {i["key"]: i["value"] for i in body["metadata"]["items"]}
    assert md["arc2-attempt-root"] == J.attempt_root("jack", jid, 1)
    spec = store.read_json(f"{J.attempt_root('jack', jid, 1)}/spec.json")
    assert spec["network"] is True and spec["env"] == {"SEED": "1"} and spec["restore"] == []
    assert {i["dst"] for i in spec["inputs"]} == {"job/run.sh", "job/data/big.bin"}

    check(store, gce, 2)
    assert c.job(jid)["state"]["shards"][0]["status"] == "running"
    k1 = box_runs(store, gcs, tmp_path, jid, 1, outputs={"ckpt/step1.txt": b"one", "run.log": b"started\n"},
                  done=False, monkeypatch=monkeypatch)
    assert (k1 / "input" / "job" / "data" / "big.bin").read_bytes() == (d / "data" / "big.bin").read_bytes()

    gce.vanish(f"arc2-{jid[:10]}-a1")                                    # Spot took it back
    check(store, gce, 30)
    sh = c.job(jid)["state"]["shards"][0]
    assert sh["preemptions"] == 1 and sh["attempts"][0]["outcome"] == "preempted (Spot)"
    assert sh["status"] == "launching" and sh["attempts"][1]["zone"] == "us-east4-c"   # lost zone goes last
    spec2 = store.read_json(f"{J.attempt_root('jack', jid, 2)}/spec.json")
    assert {r["rel"] for r in spec2["restore"]} == {"ckpt/step1.txt", "run.log"}

    k2 = box_runs(store, gcs, tmp_path, jid, 2, outputs={"ckpt/step2.txt": b"two"}, monkeypatch=monkeypatch)
    assert (k2 / "working" / "ckpt" / "step1.txt").read_bytes() == b"one"     # put back after the preemption
    check(store, gce, 34)
    v = c.job(jid)
    assert v["state"]["status"] == "done" and v["state"]["shards"][0]["attempts"][1]["outcome"] == "exited (exit 0)"
    assert f"arc2-{jid[:10]}-a2" not in [x["name"] for x in gce.vms]   # the finished box is deleted
    assert v["state"]["cost_usd"] > 0

    out = tmp_path / "out"
    got = c.download(jid, out)
    assert (out / "ckpt" / "step1.txt").read_bytes() == b"one" and (out / "ckpt" / "step2.txt").read_bytes() == b"two"
    assert (out / "s0" / "attempts" / "a2" / "DONE.json").is_file()
    assert not (out / "s0" / "attempts" / "a1" / "spec.json").exists()   # internal, never served
    assert c.logs(jid) == "started\n"
    assert any(p.name == "manifest.json" for p in got)
    assert store.list("queue/") == []                                      # finished jobs leave the queue
    led = store.read_json(f"ledger/{J.ny_day(at(34))}.json")
    assert abs(led["users"]["jack"] - v["state"]["cost_usd"]) < 1e-6


def test_other_users_cannot_see_or_cancel(store, gce, client_for, tmp_path):
    jack, eve = client_for("jack"), client_for("eve")
    jid = jack.submit_box("exp1", make_dir(tmp_path), "run.sh", hours=1)
    for path in (f"/v1/jobs/{jid}", f"/v1/jobs/{jid}/files"):
        r = eve.s.request("GET", "http://x" + path)
        assert r.status_code == 404
    assert eve.s.request("DELETE", f"http://x/v1/jobs/{jid}").status_code == 404
    assert eve.get("/v1/jobs")["jobs"] == []
    up = jack.get("/v1/jobs")["jobs"][0]
    assert up["client_key"] == "exp1"
    # eve cannot run a job on jack's upload
    upload_id = store.read_json(f"jobs/jack/{jid}/job.json")["upload_id"]
    r = eve.s.request("POST", "http://x/v1/jobs", json={"client_key": "steal", "upload_id": upload_id, "entry": "run.sh"})
    assert r.status_code == 400 and "upload_id" in r.json()["error"]


def test_bad_requests(store, client_for, tmp_path):
    c = client_for("jack")
    d = make_dir(tmp_path)
    up = c.upload_dir(d)
    for body, word in [({"client_key": "a b", "upload_id": up["id"], "entry": "run.sh"}, "client_key"),
                       ({"client_key": "x1", "upload_id": up["id"], "entry": "nope.sh"}, "entry"),
                       ({"client_key": "x2", "upload_id": up["id"], "entry": "data/big.bin"}, "entry"),
                       ({"client_key": "x3", "upload_id": up["id"], "entry": "run.sh", "hours": 30}, "hours"),
                       ({"client_key": "x4", "upload_id": up["id"], "entry": "run.sh", "env": {"A B": "1"}}, "env"),
                       ({"client_key": "x5", "upload_id": up["id"], "entry": "run.sh", "mounts": {"job": up["id"]}},
                        "mount")]:
        r = c.s.request("POST", "http://x/v1/jobs", json=body)
        assert r.status_code == 400 and word in r.json()["error"], (body, r.json())
    uid = c.s.request("POST", "http://x/v1/uploads", json={"kind": "box"}).json()["upload_id"]
    assert c.s.request("PUT", f"http://x/v1/uploads/{uid}/files/../x", data=b"1").status_code in (400, 404)
    r = c.s.request("POST", f"http://x/v1/uploads/{uid}/finish",
                    json={"files": {"a.txt": {"parts": 1, "bytes": 5, "sha256": "0" * 64}}})
    assert r.status_code == 400 and "upload again" in r.json()["error"]       # parts never arrived
    assert c.s.request("GET", "http://x/v1/me", headers={"Authorization": "Bearer nope"}).status_code == 401
    me = c.get("/v1/me")
    assert me["user"] == "jack" and me["kinds"] == ["box"]


def test_each_service_answers_only_its_own_routes(api, monkeypatch):
    import main
    c = api.test_client()
    assert c.post("/internal/tick").status_code == 404                       # the public API never runs checks
    monkeypatch.setattr(main, "ROLE", "dispatch")
    assert c.get("/v1/me", headers={"Authorization": "Bearer key-jack"}).status_code == 404
    assert c.get("/v1/health").json["role"] == "dispatch"


def test_on_demand_and_prefer_us_from_the_command_line(store, gce, client_for, tmp_path, monkeypatch, capsys):
    import boxjobs
    jack, son = client_for("jack"), client_for("son")
    me = jack.get("/v1/me")
    assert {"prefer_us", "on_demand"} <= set(me["options"]) and me["max_on_demand_vms"] == 1
    assert me["machines"]["l4x4"]["on_demand_price_per_vm_hour_usd"] == 4.00
    d = make_dir(tmp_path)
    monkeypatch.setattr(boxjobs, "Client", lambda url=None: jack)
    assert boxjobs.main(["submit-box", "--client-key", "od1", "--dir", str(d), "--entry", "run.sh", "--hours", "1",
                         "--prefer-us", "--on-demand"]) == 0
    assert "queued on-demand" in capsys.readouterr().out
    job = jack.job("od1")["job"]
    assert job["on_demand"] is True and job["prefer_us"] is True and job["est_usd"] == 5.0
    plain = son.submit_box("plain", d, "run.sh", hours=1)
    assert son.job(plain)["job"]["on_demand"] is False and son.job(plain)["job"]["prefer_us"] is False
    second = son.submit_box("od2", d, "run.sh", hours=1, on_demand=True)
    check(store, gce, 0)
    models = {b["labels"]["arc2-job"]: b["scheduling"]["provisioningModel"] for _, b in gce.inserts}
    assert models == {job["id"]: "STANDARD", plain: "SPOT"}               # od2 waits for od1
    line = boxjobs.summary(son.job(second))
    assert "queued on-demand" in line and "(waiting: on-demand boxes: 1 at a time" in line


def test_client_refuses_options_an_older_service_would_ignore(store, client_for, tmp_path, monkeypatch):
    import boxjobs
    import pytest
    monkeypatch.setattr(J, "OPTIONS", ("machine",))
    c = client_for("jack")
    with pytest.raises(boxjobs.ApiError, match="does not know .*on_demand"):
        c.submit_box("od1", make_dir(tmp_path), "run.sh", on_demand=True)
    assert store.list("uploads/jack/") == [] and c.find("od1") is None    # nothing uploaded, no Spot job made
