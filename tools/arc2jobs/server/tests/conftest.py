"""Test doubles: an in-memory bucket, a fake Compute Engine, the box agent's GCS calls on that bucket, and the real
boxjobs.py client talking to the Flask app in-process.

  D:/codex-work/venvs/arc2jobs/Scripts/python.exe -m pytest tests -q
"""
import hashlib
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("service", "vm", "client"):
    sys.path.insert(0, str(ROOT / sub))

import jobs as J  # noqa: E402
from store import MemStore  # noqa: E402

KEYS = {"jack": "key-jack", "son": "key-son", "eve": "key-eve"}


def users():
    out = {}
    for u, k in KEYS.items():
        out[u] = {"key_sha256": hashlib.sha256(k.encode()).hexdigest(), "daily_cap_usd": 100, "max_vms": 2,
                  "sa": f"arc2-box-{u}@x.iam.gserviceaccount.com"}
    return out


@pytest.fixture()
def store():
    s = MemStore()
    cfg = J.DEFAULT_CONFIG | {}
    s.write_json("config/config.json", cfg)
    s.write_json("config/users.json", users())
    return s


class FakeGce:
    """Zones answer from `plan` ("ok" / "refused" / "unknown"; default ok), keyed by zone, by (machine type, zone) or
    by (machine type, zone, "SPOT" / "STANDARD"). Created boxes appear in instances()
    unless their zone is in `hidden` (a create whose box never shows up).
    "slow-refused" / "slow-ok": the create is still running when insert() gives up (a PROVISIONING box); finish()
    settles every such operation, as Compute does minutes later."""

    def __init__(self):
        self.vms, self.inserts, self.deletes = [], [], []
        self.plan, self.hidden = {}, set()
        self.ops = {}   # operation name -> [zone, vm name, final result, finished?]

    def instances(self, label):
        k, v = label.split("=", 1)
        return [dict(x, labels=dict(x["labels"])) for x in self.vms if x["labels"].get(k) == v]

    def insert(self, zone, body):
        self.inserts.append((zone, body))
        mt = body["machineType"].rsplit("/", 1)[-1]
        model = body["scheduling"]["provisioningModel"]
        res = self.plan.get((mt, zone, model), self.plan.get((mt, zone), self.plan.get(zone, "ok")))
        if res == "refused":
            return "refused", "ZONE_RESOURCE_POOL_EXHAUSTED: stockout", None
        if res.startswith("slow-"):
            op = f"op-{len(self.inserts)}"
            self.ops[op] = [zone, body["name"], res[5:], False]
            self.vms.append({"name": body["name"], "zone": zone, "status": "PROVISIONING", "labels": dict(body["labels"])})
            return "unknown", "create still running after 150 s", op
        if zone not in self.hidden:
            self.vms.append({"name": body["name"], "zone": zone, "status": "RUNNING", "labels": dict(body["labels"])})
        return res, None, None

    def finish(self):
        for o in self.ops.values():
            zone, name, final, done = o
            if not done:
                o[3] = True
                if final == "refused":   # Compute removes a box whose create failed
                    self.vms = [v for v in self.vms if not (v["zone"] == zone and v["name"] == name)]
                else:
                    self.set_status(name, "RUNNING")

    def operation(self, zone, name):
        o = self.ops.get(name)
        if not o or not o[3]:
            return "running", None
        return ("refused", "ZONE_RESOURCE_POOL_EXHAUSTED: stockout") if o[2] == "refused" else ("ok", None)

    def delete(self, zone, name):
        self.deletes.append((zone, name))
        self.vms = [v for v in self.vms if not (v["zone"] == zone and v["name"] == name)]

    def set_status(self, name, status):
        for v in self.vms:
            if v["name"] == name:
                v["status"] = status

    def vanish(self, name):
        self.vms = [v for v in self.vms if v["name"] != name]


@pytest.fixture()
def gce():
    return FakeGce()


class MemGcs:
    """box_agent's Gcs, backed by the test bucket."""

    def __init__(self, store):
        self.s = store
        self.lock = threading.Lock()

    def download(self, name, dest, offset=None):
        data = self.s.read_bytes(name)
        if data is None:
            raise FileNotFoundError(name)
        if offset is None:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(data)
        else:
            with self.lock:
                os.lseek(dest, offset, os.SEEK_SET)
                os.write(dest, data)

    def put_bytes(self, name, data):
        self.s.write_bytes(name, data)

    def upload(self, src, name):
        self.s.write_bytes(name, Path(src).read_bytes())


@pytest.fixture()
def gcs(store):
    return MemGcs(store)


class _Resp:
    def __init__(self, r):
        self.status_code, self.content, self.headers = r.status_code, r.data, r.headers
        self.text = r.get_data(as_text=True)

    def json(self):
        import json
        return json.loads(self.content)


class _Session:
    """requests.Session look-alike that sends to the Flask test client."""

    def __init__(self, app):
        self.c, self.headers = app.test_client(), {}

    def request(self, method, url, timeout=None, params=None, data=None, json=None, headers=None):
        path = url.split("://", 1)[1].split("/", 1)[1]
        kw = {"method": method, "query_string": params, "headers": {**self.headers, **(headers or {})}}
        if json is not None:
            kw["json"] = json
        elif data is not None:
            kw["data"] = data
        return _Resp(self.c.open("/" + path, **kw))


@pytest.fixture()
def api(store, monkeypatch):
    import main
    monkeypatch.setattr(main, "_store", store)
    monkeypatch.setattr(main, "ROLE", "api")
    main._cache.clear()
    return main.app


@pytest.fixture()
def client_for(api):
    import boxjobs

    def make(user):
        c = boxjobs.Client(url="http://arc2-jobs.test", key=KEYS[user])
        c.s = _Session(api)
        c.s.headers.update({"Authorization": f"Bearer {KEYS[user]}"})
        return c
    return make
