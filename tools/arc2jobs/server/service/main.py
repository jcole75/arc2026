"""arc2-jobs: the ARC-2 team's box-job service (separate from ARC-3's arc3-jobs by Son's order, 20-Oct-2026).

A user uploads a folder and names an .ipynb / .py / .sh in it; it runs on one Spot 4x L4 box in Kaggle's GPU image
(or another box profile with `machine`, on-demand instead of Spot with `on_demand`).
Two Cloud Run services run this file: ROLE=api (the public API, key auth) and ROLE=dispatch (private; Cloud
Scheduler calls /internal/tick every 2 minutes). Every lookup is scoped to the caller's own folders, so a key never
sees another user's uploads or jobs.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import time

from flask import Flask, Response, jsonify, request

import jobs as J

ROLE = os.environ.get("ROLE", "api")
BUCKET = os.environ.get("JOBS_BUCKET", "cellensml-arc2-jobs")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = J.PART + 2**20
_store = None
_cache: dict = {}
JOB_FILE_RE = re.compile(r"^s0/a(\d+)/(.+)$")


def store():
    global _store
    if _store is None:
        from store import GcsStore
        _store = GcsStore(BUCKET)
    return _store


def cached(name, ttl=30):
    hit = _cache.get(name)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = store().read_json(name)
    val = (val or {}) if name.endswith("users.json") else J.with_defaults(val)
    _cache[name] = (time.time(), val)
    return val


def fail(status, msg):
    return jsonify({"error": msg}), status


def auth():
    h = request.headers.get("Authorization", "")
    if not h.startswith("Bearer "):
        return None
    digest = hashlib.sha256(h[7:].strip().encode()).hexdigest()
    for user, rec in cached("config/users.json").items():
        if hmac.compare_digest(rec.get("key_sha256", "-"), digest) and not rec.get("disabled"):
            return user, rec
    return None


def authed(fn):
    def wrap(*a, **kw):
        if ROLE != "api":
            return fail(404, "not here")
        who = auth()
        if who is None:
            return fail(401, "missing or unknown API key (Authorization: Bearer <key>)")
        request.user, request.user_rec = who
        return fn(*a, **kw)
    wrap.__name__ = fn.__name__
    return wrap


def spend_today(user):
    led = store().read_json(f"ledger/{J.ny_day(J.now())}.json") or {}
    return round(led.get("users", {}).get(user, 0.0), 2)


@app.get("/v1/health")
def health():
    return jsonify({"ok": True, "role": ROLE, "service": "arc2-jobs"})


@app.get("/v1/me")
@authed
def me():
    cfg, rec = cached("config/config.json"), request.user_rec
    machines = {m: {"price_per_vm_hour_usd": p["price_per_vm_hour"].get("default"), "box": p.get("label"),
                    "on_demand_price_per_vm_hour_usd": p["on_demand_price_per_vm_hour"].get("default"),
                    "max_vms": p.get("max_vms")} for m, p in (cfg.get("machines") or {}).items()}
    return jsonify({"user": request.user, "kinds": ["box"], "daily_cap_usd": rec.get("daily_cap_usd"),
                    "spend_today_usd": spend_today(request.user), "max_vms": rec.get("max_vms"),
                    "queue_paused": bool(cfg.get("paused") or rec.get("paused")), "machines": machines,
                    "max_on_demand_vms": cfg.get("max_on_demand_vms"), "options": list(J.OPTIONS)})


# ------------------------------------------------------------------ uploads
def load_upload(uid):
    if not J.UPLOAD_RE.match(uid or ""):
        return None
    return store().read_json(f"{J.upload_root(request.user, uid)}/upload.json")


@app.post("/v1/uploads")
@authed
def upload_new():
    t = J.now()
    uid = J.new_upload_id(t)
    store().write_json(f"{J.upload_root(request.user, uid)}/upload.json",
                       {"id": uid, "user": request.user, "state": "open", "created_at": J.iso(t)})
    return jsonify({"upload_id": uid})


@app.put("/v1/uploads/<uid>/files/<path:rel>")
@authed
def upload_part(uid, rel):
    up = load_upload(uid)
    if not up:
        return fail(404, "no such upload")
    if up["state"] != "open":
        return fail(409, "upload already finished")
    if not J.safe_rel(rel):
        return fail(400, "path: plain relative path, no '..'")
    try:
        part = int(request.args.get("part", "0"))
    except ValueError:
        return fail(400, "part: an integer")
    if not 0 <= part < 100000:
        return fail(400, "part: 0..99999")
    data = request.get_data()
    if len(data) > J.PART:
        return fail(413, f"a part is at most {J.PART} bytes")
    store().write_bytes(J.part_name(request.user, uid, rel, part), data)
    return jsonify({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})


@app.post("/v1/uploads/<uid>/finish")
@authed
def upload_finish(uid):
    up = load_upload(uid)
    if not up:
        return fail(404, "no such upload")
    if up["state"] == "ready":
        return jsonify(up)
    files = (request.get_json(silent=True) or {}).get("files") or {}
    if not files or len(files) > J.MAX_FILES:
        return fail(400, f"files: 1-{J.MAX_FILES} entries")
    s, root = store(), J.upload_root(request.user, uid)
    have = dict(s.list_meta(f"{root}/parts/"))
    out, total = {}, 0
    for rel, meta in files.items():
        if not J.safe_rel(rel):
            return fail(400, f"{rel!r}: plain relative path, no '..'")
        try:
            n, size, sha = int(meta["parts"]), int(meta["bytes"]), str(meta["sha256"])
        except (KeyError, TypeError, ValueError):
            return fail(400, f"{rel}: needs parts, bytes, sha256")
        sizes = [have.get(J.part_name(request.user, uid, rel, i)) for i in range(n)]
        if None in sizes or sum(sizes) != size or any(x != J.PART for x in sizes[:-1]) or n < 1:
            return fail(400, f"{rel}: the parts the server has do not add up to {size} bytes; upload again")
        if not re.match(r"^[0-9a-f]{64}$", sha):
            return fail(400, f"{rel}: sha256 must be 64 hex characters")
        out[rel] = {"parts": n, "bytes": size, "sha256": sha}
        total += size
    if total > J.MAX_UPLOAD_BYTES:
        return fail(400, "upload too large")
    up.update(state="ready", files=out, summary={"files": len(out), "bytes": total}, finished_at=J.iso(J.now()))
    s.write_json(f"{root}/upload.json", up)
    return jsonify(up)


@app.get("/v1/uploads/<uid>")
@authed
def upload_get(uid):
    up = load_upload(uid)
    if not up:
        return fail(404, "no such upload")
    return jsonify({k: v for k, v in up.items() if k != "files"} | {"files": len(up.get("files") or {})})


# ------------------------------------------------------------------ jobs
def load_job(jid):
    if not J.JOB_RE.match(jid or ""):
        return None, None
    s, root = store(), J.job_root(request.user, jid)
    job = s.read_json(f"{root}/job.json")
    return (job, s.read_json(f"{root}/state.json")) if job else (None, None)


def view(job, state):
    return {"job": job, "state": state}


@app.post("/v1/jobs")
@authed
def job_submit():
    body = request.get_json(silent=True) or {}
    s, user = store(), request.user
    key = body.get("client_key") or ""
    if J.KEY_RE.match(key):
        ref = s.read_json(f"keys/{user}/{key}")
        if ref:   # the same client_key is the same job: no second run
            job, state = load_job(ref["id"])
            return jsonify(view(job, state) | {"existing": True})
    upload = load_upload(body.get("upload_id") or "")
    mounts = {name: load_upload(mid) for name, mid in (body.get("mounts") or {}).items()}
    try:
        job = J.normalize(user, body, upload, mounts, cached("config/config.json"))
    except J.BadRequest as exc:
        return fail(400, str(exc))
    t = J.now()
    root = J.job_root(user, job["id"])
    state = J.new_state(job, t)
    s.write_json(f"{root}/job.json", job)
    s.write_json(f"{root}/state.json", state)
    s.write_json(f"keys/{user}/{key}", {"id": job["id"], "created_at": job["created_at"]})
    s.write_json(f"queue/{t.strftime('%Y%m%dT%H%M%S')}{t.microsecond:06d}_{user}_{job['id']}", {"id": job["id"]})
    return jsonify(view(job, state))


@app.get("/v1/jobs")
@authed
def job_list():
    s, prefix = store(), request.args.get("prefix", "")
    if prefix and not re.match(r"^[A-Za-z0-9._-]{1,80}$", prefix):
        return fail(400, "prefix: the start of a client_key")
    limit = min(int(request.args.get("limit", "200") or 200), 1000)
    rows = []
    for name in s.list(f"keys/{request.user}/{prefix}")[-limit:]:
        ref = s.read_json(name) or {}
        st = s.read_json(f"{J.job_root(request.user, ref.get('id', '-'))}/state.json") or {}
        rows.append({"id": ref.get("id"), "client_key": name.rsplit("/", 1)[1], "created_at": ref.get("created_at"),
                     "status": st.get("status"), "cost_usd": st.get("cost_usd"),
                     "shards": [x["status"] for x in st.get("shards", [])]})
    rows.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return jsonify({"jobs": rows})


@app.get("/v1/jobs/<jid>")
@authed
def job_get(jid):
    job, state = load_job(jid)
    return jsonify(view(job, state)) if job else fail(404, "no such job")


@app.delete("/v1/jobs/<jid>")
@authed
def job_cancel(jid):
    job, state = load_job(jid)
    if not job:
        return fail(404, "no such job")
    if state["status"] in J.FINAL:
        return jsonify({"status": state["status"], "note": "already finished"})
    store().write_json(f"{J.job_root(request.user, jid)}/cancel.json", {"at": J.iso(J.now()), "by": request.user})
    return jsonify({"status": "cancelling", "note": "the next check (within ~2 minutes) stops its box"})


def file_list(user, jid):
    """Every file a job has written, by attempt: the newest attempt with outputs is the result; earlier attempts'
    outputs are partial; everything outside working/ is a log."""
    s, root = store(), J.job_root(user, jid)
    objs = s.list_meta(f"{root}/s0/")
    rows, with_out = [], set()
    for name, size in objs:
        rel = name[len(root) + 1:]
        m = JOB_FILE_RE.match(rel)
        if not m:
            continue
        n, rest = int(m.group(1)), m.group(2)
        rows.append((n, rest, rel, size))
        if rest.startswith("working/"):
            with_out.add(n)
    newest = max(with_out) if with_out else None
    shas = {}
    if newest is not None:
        man = s.read_json(f"{root}/s0/a{newest}/manifest.json") or {}
        shas = {f"working/{k}": v.get("sha256") for k, v in (man.get("files") or {}).items()}
    out = []
    for n, rest, rel, size in rows:
        if rest.startswith("working/"):
            kind = "result" if n == newest else "partial"
        elif rest == "spec.json":
            continue   # internal: what the box was told
        else:
            kind = "log"
        out.append({"path": rel, "kind": kind, "bytes": size,
                    "sha256": shas.get(rest) if kind == "result" else None})
    return out


@app.get("/v1/jobs/<jid>/files")
@authed
def job_files(jid):
    job, _ = load_job(jid)
    if not job:
        return fail(404, "no such job")
    return jsonify({"files": file_list(request.user, jid)})


@app.get("/v1/jobs/<jid>/files/<path:rel>")
@authed
def job_file(jid, rel):
    job, _ = load_job(jid)
    if not job:
        return fail(404, "no such job")
    if not JOB_FILE_RE.match(rel) or not J.safe_rel(rel) or rel.endswith("/spec.json"):
        return fail(404, "no such file")
    s = store()
    name = f"{J.job_root(request.user, jid)}/{rel}"
    size = s.size(name)
    if size is None:
        return fail(404, "no such file")
    rng = request.headers.get("Range", "")
    m = re.match(r"^bytes=(\d+)-(\d*)$", rng)
    if m:
        start = int(m.group(1))
        end = min(int(m.group(2)) if m.group(2) else size - 1, start + 32 * 2**20 - 1, size - 1)
        if start >= size:
            return Response(b"", status=206, headers={"Content-Range": f"bytes */{size}"})
        return Response(s.read_range(name, start, end), status=206, mimetype="application/octet-stream",
                        headers={"Content-Range": f"bytes {start}-{end}/{size}"})
    if size > 32 * 2**20:
        return fail(416, "large file: ask for byte ranges (Range: bytes=start-end)")
    return Response(s.read_bytes(name), mimetype="application/octet-stream")


# ------------------------------------------------------------------ dispatcher
@app.post("/internal/tick")
def tick():
    if ROLE != "dispatch":   # Cloud Run IAM (OIDC from Cloud Scheduler) guards the dispatch service itself
        return fail(404, "not here")
    import dispatch
    from gce import Gce
    t = dispatch.Tick(store(), Gce(), budget_s=420)
    t.run()
    return jsonify(t.report)
